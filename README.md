# MNIST: autoencoder e classificazione con RProp

Questo progetto nasce da una domanda semplice: per riconoscere una cifra, è
meglio dare al classificatore i 784 pixel dell'immagine oppure una
rappresentazione più compatta imparata da un autoencoder?

Ho confrontato la baseline sui pixel con cinque codifiche latenti di dimensione
25, 50, 75, 100 e 125. I classificatori mantengono lo stesso livello nascosto
da 64 neuroni e la stessa uscita a 10 classi; cambia solo la dimensione
dell'input. Ogni configurazione è stata ripetuta con cinque seed.

[Apri la presentazione del progetto](report/Presentazione.pptx)

## Risultato in breve

Nel confronto principale, la codifica a 50 feature ha ottenuto l'accuracy media
più alta sul test set. Ogni valore è la media ± deviazione standard di cinque
run del classificatore.

| Input del classificatore | Accuracy test |
|---|---:|
| Pixel grezzi (784) | 93,96% ± 0,15% |
| Codifica m = 25 | 94,52% ± 0,21% |
| **Codifica m = 50** | **95,25% ± 0,32%** |
| Codifica m = 75 | 95,01% ± 0,21% |
| Codifica m = 100 | 94,63% ± 0,25% |
| Codifica m = 125 | 94,48% ± 0,25% |

Nel mio esperimento, m=50 supera la baseline raw di circa 1,29 punti
percentuali. Non è una regola generale: è il risultato ottenuto con questo
dataset, questa architettura e il protocollo descritto qui sotto.

I dati della tabella sono in [`results/final_table.csv`](results/final_table.csv).
Il grafico mostra i singoli seed e la media con deviazione standard:

![Accuracy sul test set per rappresentazione](results/figures/clf_test_accuracy.png)

## Come funziona

MNIST contiene immagini in scala di grigio da 28×28 pixel. Dopo la
normalizzazione tra 0 e 1, ogni immagine diventa un vettore di 784 valori.

```text
immagine MNIST (784 valori)
           │
           ├── baseline raw ─────────────────────────┐
           │                                         │
           └── encoder 784 → m → codice latente ─────┤
                                                     ▼
                                  classificatore: input → 64 sigmoid → 10 classi
```

L'autoencoder impara a comprimere l'immagine in `m` valori e poi a ricostruirla.
Il classificatore usa o i pixel originali o il codice prodotto dall'encoder.

### Protocollo

- **Dati:** 20.000 immagini per il training, 5.000 per la validation e 5.000
  per il test. Training e validation provengono dal training ufficiale MNIST;
  il test proviene dal test ufficiale. Gli split sono stratificati e fissati
  con seed 42.
- **Autoencoder:** architetture `784 → m → 784`, con sigmoide e loss MSE.
  Gli encoder principali usano seed 42; i seed 1 e 2 sono disponibili per
  l'analisi di robustezza.
- **Classificatore:** un hidden layer sigmoidale da 64 neuroni e 10 logits in
  uscita. Si usa `CrossEntropyLoss`, senza applicare una softmax esplicita al
  modello.
- **Ottimizzazione:** RProp full-batch. Il passo iniziale è 0,01; i passi
  individuali vengono adattati durante l'addestramento.
- **Arresto:** la validation loss seleziona il checkpoint migliore. Si richiede
  un miglioramento relativo minimo dello 0,1%; patience 100 e massimo 10.000
  epoche.
- **Ripetizioni:** cinque seed (1–5) del classificatore per ciascuna delle sei
  rappresentazioni: raw e le cinque dimensioni latenti.

L'early stopping e la scelta dei checkpoint si basano sulla validation. Le
metriche sul test sono riportate per valutare i modelli selezionati.

### Ricostruzioni dell'autoencoder

Qui sono mostrate alcune immagini di test originali e le ricostruzioni ottenute
con le diverse dimensioni latenti:

![Ricostruzioni MNIST per dimensione latente](results/figures/ae_reconstructions_test.png)

## Esecuzione

Servono Python 3.10+ e i pacchetti elencati in
[`requirements.txt`](requirements.txt). Per creare un ambiente locale:

```bash
python -m venv .venv
```

Su Windows, attivarlo da PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Su macOS o Linux:

```bash
source .venv/bin/activate
```

Installare i pacchetti e preparare i dati:

```bash
python -m pip install -r requirements.txt
python data.py
```

`data.py` scarica MNIST al primo avvio, crea gli split e li salva localmente in
`data/processed/`. La cartella `data/` non è inclusa in Git.

### Verifiche rapide

```bash
python check_data.py
python autoencoder.py --check-model
python classifier.py --smoke-test
```

Il primo comando controlla gli split e salva `samples.png`; gli altri due
verificano le architetture e un aggiornamento RProp senza lanciare training
completi.

### Ripetere gli esperimenti

L'ordine della pipeline principale è:

```bash
python autoencoder.py --all --seed 42
python compare_autoencoders.py
python extract_features.py
python classifier.py --all
python plot_results.py
```

Gli addestramenti completi possono richiedere tempo, soprattutto su CPU.
`classifier.py --all` esegue 30 configurazioni. Per opzioni e valori
predefiniti:

```bash
python autoencoder.py --help
python classifier.py --help
python run_classifier_campaign.py --help
```

Per una singola esecuzione del classificatore, ad esempio m=50 con seed 1:

```bash
python classifier.py --representation m50 --seed 1
```

## Risultati e riproducibilità

- `checkpoints/` contiene i pesi dei modelli selezionati.
- `results/` contiene metriche, log per epoca, tabelle e grafici.
- `data/` viene generata localmente; il dataset non viene committato.
- `results/campaigns/combined_comparison.csv` raccoglie anche il confronto tra
  le campagne CPU e RTX 3080.

Una nota importante sul confronto tra computer: la baseline raw usa gli stessi
input in entrambe le campagne, mentre le impronte delle feature latenti non
coincidono. Per questo il confronto hardware è controllato per raw, ma i
risultati latenti delle due macchine vanno letti separatamente.

## Struttura del repository

```text
data.py                         caricamento MNIST e creazione degli split
check_data.py                   controlli sui dati e visualizzazione esempi
autoencoder.py                  modello, training e checkpoint degli encoder
compare_autoencoders.py         confronto delle ricostruzioni e degli encoder
extract_features.py             estrazione delle rappresentazioni latenti
classifier.py                   classificatore e training RProp
run_classifier_campaign.py      esecuzione riprendibile di una campagna
compare_classifier_campaigns.py  confronto tra campagne
plot_results.py                 tabelle e grafici finali
create_presentation.py          generazione della presentazione dai risultati
checkpoints/                    pesi dei modelli
results/                        metriche e risultati sperimentali
report/Presentazione.pptx       presentazione della tesina
```
