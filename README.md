# PolyCache

Cache della KV per l'inferenza locale, esterna all'engine. L'engine la usa solo attraverso un'interfaccia astratta: in
mezzo passano token, byte opachi delle righe KV e una chiave di compatibilità, nessun tipo dell'engine. Il primo engine
che la usa è `strata-poly` (PolyStrata), con Tiel Coder 35B-A3B su una Tesla V100 da 16 GB. L'integrazione con l'engine
non sta in questo repository.

**Stato: v1, 2026-11-29.** Cache completa e verificata dai test senza GPU.

## Interfaccia (`src/kv_cache_provider.hpp`)

| Operazione | Cosa fa |
| --- | --- |
| `describe(Description)` | l'engine dichiara la chiave di compatibilità (modello e impostazioni che cambiano il significato dei byte), i byte per token delle righe KV e la grana in token (128) |
| `chain(ids, n)` | gli id dei blocchi interi tra n token: la catena di hash |
| `match(ids, n)` | quanti blocchi consecutivi dall'inizio ci sono; guarda solo i metadati |
| `has(id)` | se il blocco c'è |
| `fetch(ids)` | porta in RAM le righe dei blocchi, in ordine, sul thread della cache; ritorna subito con un oggetto `Fetch` su cui si attende blocco per blocco (`wait(i)`, null se il blocco manca o è corrotto) |
| `put(id, parent, depth, flags, rows)` | salva un blocco: ritorna subito, la scrittura su disco avviene sul thread della cache, e un errore di scrittura resta lì |
| `hint(id, data, n)` | 32 byte riservati per nodo, oggi non letti (serviranno per i successori osservati e il vettore di intento) |
| `flush()`, `stats()` | attende le scritture in corso; contatori dell'albero |

Un'altra cache può sostituire questa implementando solo l'interfaccia.

## Implementazione (`src/block_cache.hpp`, `src/block_cache.cpp`)

- **Albero a catena di hash, grana 128 token.** Il blocco i sono i token [128·i, 128·(i+1)).
  - Le chiavi sono `h_0 = H(chiave di compatibilità)` e `h_i = H(h_{i-1} ‖ token del blocco i)`, con H a 128 bit (due
    XXH64).
  - I blocchi sono immutabili: scritti una volta, mai modificati.
- **Nodo:** padre, profondità, un byte di flag, posizione (RAM e/o segmento su disco), checksum delle righe, ultimo
  uso, numero di accessi, 32 byte riservati. Il flag `kFromReplay` segna un blocco calcolato da uno stato ricostruito
  invece che esatto.
- **RAM:** un budget in byte.
  - Lo scarto avviene per ultimo uso e, a parità, prima il nodo più profondo: il tronco comune sopravvive alle foglie.
  - Un blocco non ancora scritto su disco non viene scartato.
- **Disco:** persistente tra i riavvii, organizzato come `DIR/<chiave>/`:
  - `seg-NNNNNN.dat`: segmenti in sola aggiunta, 1 GiB l'uno;
  - `index.bin`: record fissi da 128 byte, ciascuno con il proprio checksum; una coda troncata viene tagliata al
    caricamento;
  - `usage.bin`: ultimo uso e accessi, salvato all'uscita;
  - `key.txt`: la chiave in chiaro.

  Altre regole:
  - Cache di modelli o impostazioni diverse convivono in cartelle diverse.
  - All'avvio si ricarica l'indice, non i byte.
  - Un blocco scartato dalla RAM resta su disco.
  - La lettura verifica il checksum: un blocco corrotto esce dall'albero e la fetch si ferma lì.
  - Oltre il budget del disco, i blocchi nuovi restano solo in RAM.
- **Thread:**
  - Ce ne sono due, uno per la scrittura e uno per la fetch, con priorità CPU e I/O ridotte. Nessuno dei due tiene il
    mutex durante l'I/O, quindi le chiamate dal thread della richiesta aspettano al più una ricerca nella tabella.
  - Il writer scrive i dati, esegue `fdatasync`, poi scrive i record dell'indice e un altro `fdatasync`; solo allora il
    blocco conta come su disco.
  - Le pagine scritte escono dalla page cache (`POSIX_FADV_DONTNEED`).

## Compilare e provare

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/block_cache_test /dev/shm/block_cache_test   # la cartella viene svuotata all'inizio e alla fine
```

`tests/block_cache_test.cpp` non usa la GPU. Prova:
- la catena di hash;
- indice, `match` e `has`;
- lo scarto dalla RAM;
- la rilettura dal disco dopo un riavvio;
- un blocco corrotto;
- un indice troncato;
- il disco pieno;
- un errore di scrittura che non arriva al chiamante.

Passa anche sotto TSan e ASan.

## Limiti noti di v1

- **Disco:** nessuno scarto dal disco; il budget limita solo le scritture nuove.
- **Blocco corrotto:** esce dall'albero alla prima fetch, ma il suo record nell'indice è integro, quindi torna al
  riavvio successivo finché una fetch non lo scarta di nuovo.
- **Statistiche d'uso:** ultimo uso e accessi si salvano solo all'uscita pulita del processo.
- **Fuori da v1:** compressione (q8/q4), previsione del nodo successivo, vettore di intento.

## Licenza

Da decidere.
