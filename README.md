# PolyCache

**Cache persistente della KV per l'inferenza locale di modelli ibridi (attenzione + ricorrenti), indipendente
dall'engine.**

PolyCache tiene le righe KV dei prompt già letti in un albero di blocchi immutabili da 128 token, in due livelli
(RAM e disco), e le restituisce all'engine quando una richiesta nuova inizia con un prefisso già visto. È pensata per
gli agenti di coding (Claude Code e simili) serviti da un modello locale. Questi agenti rimandano a ogni turno
decine di migliaia di token quasi identici, e rileggerli costa minuti.

Il primo engine che la usa è `strata-poly` di [PolyStrata](https://github.com/simplexai-labs/PolyStrata), con Tiel
Coder 35B-A3B (architettura `qwen35moe`: 10 strati di attenzione e 30 ricorrenti GDN) su una Tesla V100 da 16 GB.

> **Stato: v1 (2026-11-29).** La cache è completa e coperta da test senza GPU. L'integrazione con `strata-poly` è
> sperimentale (branch `exp/block-cache` di PolyStrata, opzione `--block-cache`) ed è misurata su una sola macchina.

---

## Indice

- [Perché esiste](#perché-esiste)
- [L'idea: in cache solo la KV, lo stato si ricostruisce](#lidea-in-cache-solo-la-kv-lo-stato-si-ricostruisce)
- [Cosa cambia rispetto alla conversation cache di strata-poly](#cosa-cambia-rispetto-alla-conversation-cache-di-strata-poly)
- [Architettura](#architettura)
- [Interfaccia `KvCacheProvider`](#interfaccia-kvcacheprovider)
- [Implementazione](#implementazione)
- [Integrazione con strata-poly](#integrazione-con-strata-poly)
- [Misure](#misure)
- [Compilare e provare](#compilare-e-provare)
- [Limiti noti e roadmap](#limiti-noti-e-roadmap)
- [Licenza](#licenza)

---

## Perché esiste

### Il carico: un agente di coding su un modello locale

Claude Code costruisce ogni richiesta come `tools → system → messages` e a ogni turno rimanda tutta la
conversazione. Le API di Anthropic rendono questo carico economico con la prompt cache: un prefisso identico
byte per byte a uno già visto non si ricalcola. Un server locale deve fare lo stesso, altrimenti ogni turno
rilegge tutto. Con Tiel su V100 il prefill va a ~1100 token/s, quindi un contesto da 135K token costa ~3 minuti
di lettura.

### Cosa offriva già `strata-poly`, e dove si fermava

`strata-poly` ha una *conversation cache* in RAM che funziona bene nel caso semplice: 44–88 token riletti per turno
sulla sessione principale. Sul carico reale però mostrava limiti strutturali:

| Problema | Effetto misurato |
| --- | --- |
| **Nessuna persistenza.** Lo spill su disco usa file temporanei senza nome, che spariscono alla chiusura. | Ogni riavvio del server riparte da zero: ~176 s per rileggere 135K token. |
| **Unità di cache = conversazione intera**, con scarto LRU per conversazione. | Quasi-duplicati che riempiono la RAM (26 conversazioni, da 33,7 a 53 GB). Il tronco comune non sopravvive alle foglie. |
| **Ricerca lineare**: il prompt nuovo si confronta token per token con tutti gli slot (`common()`). | Costo che cresce con il numero di conversazioni in pausa. |
| **Ripresa solo dai checkpoint dello stato ricorrente** (~63 MiB ciascuno, al massimo 24 per conversazione, ogni 2048 token). | Una variante del prompt rilegge fino al checkpoint precedente: centinaia o migliaia di token. |
| **Spill letto dal disco meccanico** quando i byte escono dalla page cache. | Un ripristino di 30720 token ha impiegato 13,6 s. |

### L'obiettivo

Un albero dei prefissi in stile DeepSeek/Anthropic, con queste proprietà:

- indicizzato per hash;
- condiviso tra conversazioni;
- **persistente tra i riavvii**;
- con i rami caldi in RAM e quelli freddi su disco;
- mantenuto da thread in background, mai nel percorso della richiesta.

Va bene per qualunque engine, purché sappia salvare e caricare le proprie righe KV.

---

## L'idea: in cache solo la KV, lo stato si ricostruisce

Un modello ibrido ha bisogno di **due** cose per riprendere da una posizione *p*:

1. le righe KV degli strati di attenzione per i token `[0, p)`. Crescono con *p*: per Tiel sono 2,88 MB ogni 128
   token;
2. lo **stato ricorrente** degli strati GDN in *p*. Ha dimensione fissa, ma è grande: ~63 MiB.

Le cache classiche per i modelli ibridi salvano lo stato in alcuni punti (checkpoint) e riprendono solo da lì. Uno
stato ogni 128 token costerebbe ~22 volte la KV dello stesso tratto, quindi i checkpoint devono restare radi, e
questo rende la ripresa grossolana.

PolyCache fa una scelta diversa: **non salva mai lo stato ricorrente**. La cache contiene solo righe KV, esatte,
blocco per blocco. Quando serve uno stato in *r*, l'engine:

1. carica dalla cache le righe KV esatte `[0, r)`;
2. azzera lo stato ricorrente in `s = r − K`;
3. rilegge i K token `[s, r)` per ricostruire lo stato. In questo passaggio ricalcola anche le righe KV di quel
   tratto;
4. rimette al loro posto le righe esatte `[s, r)`, sovrascrivendo quelle appena ricalcolate.

L'ipotesi su cui si regge: gli strati GDN hanno una memoria con decadimento a porta, quindi lo stato in *r* dipende
soprattutto dagli ultimi token. Uno stato ricostruito su K = 128 token è un'approssimazione sufficiente, perché
l'informazione a lungo raggio passa comunque dall'attenzione, che vede la KV esatta. È un'ipotesi da verificare con
misure, non una garanzia (vedi [Misure](#misure)).

Cosa si guadagna:

- **Ripresa fine**: con grana 128 e K = 128 si rileggono al più ~255 token più il messaggio nuovo, contro le
  centinaia o migliaia della ripresa dai checkpoint.
- **Spazio**: solo KV, nessuno stato da 63 MiB per ancora. 1 GiB tiene ~47K token.
- **Contratto semplice**: la cache vede solo token e byte opachi. Lo stato ricorrente, che è la parte specifica
  dell'architettura, resta tutto nell'engine.

I blocchi calcolati *dopo* una ripresa approssimata portano il flag `kFromReplay`, così la deriva si può misurare e,
in futuro, gestire con una politica dedicata.

---

## Cosa cambia rispetto alla conversation cache di strata-poly

| | Conversation cache (`conversations.hpp`) | PolyCache |
| --- | --- | --- |
| Unità | conversazione intera, con blob condivisi per riferimento | blocco immutabile da 128 token |
| Indice | nessuno: confronto lineare dei token con ogni slot | catena di hash a 128 bit, ricerca sui soli metadati |
| Contenuto | KV + stati ricorrenti nei checkpoint | solo KV; stato ricostruito dall'engine (replay di K token) |
| Granularità della ripresa | checkpoint ogni 2048 token (al massimo 24) | 128 token + K |
| Scarto | LRU per conversazione | LRU per blocco, a parità prima il più profondo (il tronco resta) |
| Disco | spill temporaneo senza nome, perso alla chiusura | segmenti in sola aggiunta + indice con checksum, **persistente** |
| Riavvio | cache vuota | si ricarica l'indice (non i byte); i blocchi si leggono su richiesta |
| Integrità | non verificata | checksum per blocco e per record; un blocco corrotto esce dall'albero |
| Separazione dall'engine | parte dell'engine | interfaccia astratta senza tipi dell'engine, sostituibile |
| Modelli o impostazioni diversi | una cache per processo | cartelle separate per chiave di compatibilità, convivono |

Cosa resta all'engine (non nuovo, ma necessario): la **tip**, cioè lo stato esatto in n−1 dell'ultimo prompt,
tenuto in RAM. Quando una richiesta ripete o prosegue l'ultima, si riprende da lì con un solo token riletto, senza
replay.

---

## Architettura

```
 richiesta (token) ──► engine
                        │  resume():
                        │   1. extend: prosegue la sequenza viva (niente da fare)
                        │   2. tip:    stato esatto in n-1 dell'ultimo prompt
                        │   3. replay: KV [0,r) dalla cache + K token riletti
                        │   (si sceglie il percorso che rilegge meno token)
                        │
                        │  durante la lettura: put() di ogni blocco completato
                        ▼
                 KvCacheProvider   (interfaccia: token, byte opachi, chiave)
                        │
          ┌─────────────┼──────────────────────┐
          ▼             ▼                      ▼
   RAM: budget    thread fetcher         thread writer        (nice 10, I/O al livello più basso)
   LRU, il più          ▲                      │
   profondo esce        │                      ▼
   prima           disco: DIR/<chiave>/
                     seg-NNNNNN.dat   righe, sola aggiunta, 1 GiB per segmento
                     index.bin        record da 128 B, ciascuno con checksum
                     usage.bin        ultimo uso e accessi
                     key.txt          chiave in chiaro
```

---

## Interfaccia `KvCacheProvider`

`src/kv_cache_provider.hpp` è l'unico contratto tra engine e cache. Non vi passa nessun tipo dell'engine, solo:

- **token**: id `int32`;
- **righe KV**: byte opachi, quelli che l'engine scrive con il proprio `save_rows()`; la cache non li interpreta mai;
- **chiave di compatibilità**: il modello e ogni impostazione che cambia il significato di quei byte.

| Operazione | Cosa fa |
| --- | --- |
| `describe(Description)` | l'engine dichiara la chiave di compatibilità, i byte per token delle righe e la grana (128). Ritorna falso, con il motivo, se la cache non può servirlo |
| `chain(ids, n)` | gli id dei ⌊n/grana⌋ blocchi interi: la catena di hash |
| `match(ids, n)` | quanti blocchi consecutivi dall'inizio sono in cache; guarda solo i metadati |
| `has(id)` | se il blocco è in cache |
| `fetch(ids)` | porta in RAM le righe dei blocchi, in ordine, sul thread della cache. Ritorna subito un oggetto `Fetch`: `wait(i)` attende il blocco i e restituisce null se manca o è corrotto; da lì in poi la catena non è più un prefisso |
| `put(id, parent, depth, flags, rows)` | salva un blocco. Ritorna subito; la scrittura su disco avviene sul thread della cache, e un errore di scrittura resta lì |
| `hint(id, data, n)` | 32 byte riservati per nodo. v1 li conserva ma non li legge |
| `flush()`, `stats()` | attende le scritture in corso; contatori dell'albero |

Un'altra cache (per esempio con compressione, su rete o su un altro supporto) può sostituire questa implementando
solo l'interfaccia. Allo stesso modo, un altro engine può usare questa cache implementando il salvataggio e il
caricamento delle proprie righe e la ricostruzione del proprio stato.

---

## Implementazione

File: `src/block_cache.hpp` e `src/block_cache.cpp`, ~760 righe, senza dipendenze esterne oltre ai thread.

### Catena di hash

- Il blocco i comprende i token `[128·i, 128·(i+1))`.
- `h_0 = H(chiave di compatibilità)`, `h_i = H(h_{i−1} ‖ token del blocco i)`, con H a 128 bit (due XXH64 con semi
  diversi).
- L'id di un blocco identifica tutto il prefisso fino alla sua fine. Due conversazioni che iniziano allo stesso modo
  condividono gli stessi nodi senza confrontare i token.

### Nodo

Ogni nodo contiene:

- padre e profondità;
- un byte di flag (`kFromReplay`);
- la posizione dei dati: in RAM, in un segmento su disco o in entrambi;
- il checksum delle righe;
- ultimo uso e numero di accessi;
- 32 byte riservati (`hint`).

I blocchi sono immutabili: si scrivono una volta e non si modificano più.

### RAM

- Ha un budget in byte.
- Lo scarto avviene per ultimo uso e, a parità, esce prima il nodo più profondo: il tronco comune (system prompt,
  inizio della sessione) sopravvive alle foglie.
- Un blocco non ancora scritto su disco non viene scartato.

### Disco

Persistente tra i riavvii, in `DIR/<chiave>/`, dove `<chiave>` sono i primi 64 bit di `H(chiave)` in esadecimale:

- `seg-NNNNNN.dat`: le righe, una dopo l'altra, in segmenti in sola aggiunta da 1 GiB. La scrittura è sequenziale,
  adatta anche a un disco meccanico;
- `index.bin`: record fissi da 128 byte, ciascuno con il proprio checksum. Una coda troncata da un crash viene
  tagliata al caricamento;
- `usage.bin`: ultimo uso e accessi, salvati all'uscita;
- `key.txt`: la chiave in chiaro, per diagnosi.

Altre regole:

- All'avvio si ricarica l'indice, non i byte.
- Un blocco scartato dalla RAM resta su disco.
- Ogni lettura verifica il checksum: un blocco corrotto esce dall'albero e la fetch si ferma lì.
- Oltre il budget del disco, i blocchi nuovi restano solo in RAM.

### Thread e ordine delle scritture

- Ci sono due thread, un writer e un fetcher, entrambi con priorità ridotta: `nice 10` e I/O best-effort al livello
  più basso. Così non sottraggono tempo ai thread degli esperti dell'engine.
- Nessuno dei due tiene il mutex durante l'I/O, quindi una chiamata dal thread della richiesta aspetta al più una
  ricerca nella tabella.
- Il writer scrive i dati, esegue `fdatasync`, poi scrive i record dell'indice ed esegue un altro `fdatasync`. Solo
  allora il blocco conta come su disco. Un crash lascia quindi al più una coda di indice da tagliare, mai un record
  che punta a dati non scritti.
- Le pagine appena scritte escono dalla page cache (`POSIX_FADV_DONTNEED`), per non togliere RAM al modello e al
  livello caldo.

---

## Integrazione con strata-poly

L'integrazione non sta in questo repository, ma nel branch `exp/block-cache` di PolyStrata:

- `engine/src/poly/block_resume.hpp`: la logica di ripresa;
- `engine/src/poly/main.cpp`: le opzioni.

Il branch contiene una copia identica di `kv_cache_provider.hpp` e `block_cache.*`.

```
strata-poly ... --block-cache DIR [--block-cache-mib N] [--block-cache-disk-mib N] [--replay-tokens K]
```

- **Ripresa.** Per una richiesta di n token che non prosegue la sequenza viva, si calcolano due costi e si sceglie
  il minore:
  - **tip**: si riprende dallo stato esatto in n−1 dell'ultimo prompt e si rileggono `n − tip` token;
  - **replay**: `r` è il massimo tra il prefisso comune con la sequenza viva e 128 × i blocchi in cache, e si
    rileggono `(r − s) + (n − r)` token.
- **Scrittura.** Ogni blocco completato durante la lettura del prompt va subito in `put()`, dentro il tempo della
  lettura. In origine le copie dalla GPU venivano fatte tutte dopo la risposta, e dopo un prompt da 30K token
  (237 blocchi) trattenevano la richiesta successiva per 569 ms.
- **Diagnosi**:
  - una riga di log per richiesta, con il percorso scelto, i conteggi e i tempi;
  - `STRATA_BLOCK_VERIFY=1` confronta byte per byte le righe caricate e quelle rimesse dopo il replay;
  - `STRATA_BLOCK_SEEN=1` misura quanto di una richiesta era già in una sequenza precedente;
  - `STRATA_BLOCK_NO_TIP=1` e `STRATA_BLOCK_TIP_TWICE=1` misurano il costo della tip.
- **Esclusioni in v1**: `--batch`, `--pinned-session`, `--pin-dir`, le immagini e i comandi `SAVE`/`RESTORE`. Senza
  `--block-cache` il comportamento dell'engine non cambia.

---

## Misure

Tutte le misure vengono da una sola macchina: Tesla V100-SXM2-16GB, 12 vCPU, 98 GB di RAM, disco meccanico. Modello
Tiel Coder 35B-A3B UD-Q4_K_XL, prompt da 12K a 31K token.

### Qualità della ripresa con replay, al variare di K

26 domande puntuali su 4 documenti reali, poste dopo una ripresa via replay. Con K = ∞ lo stato è ricostruito
leggendo tutto il prefisso, quindi è esatto.

| K | Risposte corrette | Tempo di prompt (mediana) |
| ---: | ---: | ---: |
| ∞ (esatto) | 25/26 | 13,3 s |
| 256 | 25/26 | 2,0 s |
| **128 (default)** | **25/26** | **1,8 s** |
| 64 | 25/26 | 1,6 s |
| 32 | 24/26 | 1,5 s |

- La domanda sbagliata con K ≥ 64 è la stessa sbagliata anche con lo stato esatto.
- K = 32 aggiunge un errore.
- In tutte le prove, `STRATA_BLOCK_VERIFY` riporta i blocchi caricati uguali byte per byte e le righe `[s, r)`
  rimesse esattamente.

### Deriva su riprese consecutive

30 riprese di fila, ciascuna dallo stato ricostruito dalla precedente (K = 128), con 8 domande di controllo dopo
la 1ª, la 10ª e la 30ª ripresa:

- le risposte corrette restano **8/8** in tutti e tre i punti;
- in 30 casi su 30 i token riletti restano entro il limite previsto (grana + K + messaggio nuovo);
- alla fine l'albero contiene 169 nodi (465 MiB), di cui 37 marcati `kFromReplay`.

### Percorsi veloci

| Caso | Token riletti | Tempo di prompt |
| --- | ---: | ---: |
| ripetizione dell'ultimo prompt (tip), 16,7K token | 1 | 43–79 ms |
| ripetizione dell'ultimo prompt (tip), 30,6K token | 1 | 43–47 ms |
| prosecuzione di 21 token (extend), 30,7K token | 21 | 120–138 ms |

- Sull'intera sessione di prova, il 90,9% dei token dei prompt non è stato riletto.
- Il salvataggio della tip costa ~25 ms a richiesta. Su questa VM le copie GPU→host vanno a 3,3 GB/s: è il costo
  dominante dei percorsi veloci.

---

## Compilare e provare

Servono un compilatore C++20 e CMake ≥ 3.16. Nessuna GPU e nessuna dipendenza esterna.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/block_cache_test /dev/shm/block_cache_test   # la cartella viene svuotata all'inizio e alla fine
```

`tests/block_cache_test.cpp` verifica:

- la catena di hash;
- l'indice, `match` e `has`;
- lo scarto dalla RAM;
- la rilettura dal disco dopo un riavvio;
- un blocco corrotto;
- un indice troncato;
- il disco pieno;
- un errore di scrittura che non arriva al chiamante.

I test passano anche sotto ThreadSanitizer e AddressSanitizer.

La libreria si chiama `polycache` (statica): `target_link_libraries(<tuo-target> PRIVATE polycache)`.

---

## Limiti noti e roadmap

**Limiti di v1**

- **Nessuno scarto dal disco.** Il budget del disco limita solo le scritture nuove; quando è pieno, i blocchi nuovi
  restano solo in RAM.
- **Blocco corrotto.** Esce dall'albero alla prima fetch, ma il suo record nell'indice è integro. Al riavvio
  successivo torna, finché una fetch non lo scarta di nuovo.
- **Statistiche d'uso.** Ultimo uso e accessi si salvano solo all'uscita pulita del processo.
- **Una sola sequenza viva.** La ripresa è pensata per un engine che tiene una sequenza alla volta in VRAM.
- **Validazione limitata.** La qualità del replay è misurata su un solo modello e un solo insieme di domande. Su
  altre architetture ibride va rimisurata prima di fidarsi del default K = 128.

**Prossimi passi**

- Scarto dal disco con una temperatura per nodo (recenza, frequenza, numero di rami che lo attraversano).
- Preriscaldamento all'avvio dei rami che erano caldi alla chiusura.
- Compressione delle righe (q8/q4), da misurare contro la qualità.
- Previsione del nodo successivo e "vettore di intento" nei 32 byte di `hint`, per anticipare le fetch dal disco.
- Tip in VRAM sulle macchine con copie GPU→host lente: una primitiva dell'engine che copia lo stato in un buffer
  sulla GPU (63 MiB) invece che in RAM.
- Ancore di stato opzionali nei punti marcati dal client (i `cache_control` di Claude Code), per i casi in cui il
  replay non bastasse.

---

## Licenza

Da decidere.
