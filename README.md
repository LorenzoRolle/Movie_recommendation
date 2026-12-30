# Raccomandazione di film con fattorizzazione a basso rango

Progetto 14 di Computational Linear Algebra for Large-Scale Problems.

**Domanda di ricerca:** un errore di ricostruzione più basso sui voti osservati produce necessariamente raccomandazioni migliori per i film non ancora visti?

L'idea è approssimare la matrice utenti × film come R ≈ UVᵀ, usando solo i voti osservati. Le celle vuote sono voti sconosciuti, non zeri.

## Organizzazione

Usiamo un **Jupyter notebook** e un **file `.py`**.

- `recommender.py`: caricamento dati, split, baseline, ALS e metriche.
- `progetto.ipynb`: esplorazione, esperimenti, tabelle e grafici. Importa le funzioni da `recommender.py`.

Il file `.py` fa risparmiare tempo: il codice sta in un posto solo, si riusa sui due dataset ed è più facile da testare e condividere.

```
progetto/
  data/
    ml-latest-small/    ratings.csv, movies.csv
    ml-1m/              ratings.dat, movies.dat
  recommender.py
  progetto.ipynb
  requirements.txt
  README.md
```

In cima al notebook, per ricaricare il `.py` dopo le modifiche:

```python
%load_ext autoreload
%autoreload 2
```

`requirements.txt`: `numpy`, `pandas`, `scipy`, `matplotlib`, `jupyter` (annotare le versioni usate nel report).

## Dataset

MovieLens è la nostra scelta: l'handbook chiede solo un dataset pubblico di rating.

| Dataset | Voti | Utenti | Film | Uso |
|---|---|---|---|---|
| Versione piccola (`ratings.csv`, sembra *ml-latest-small*) | 100.004 | 671 | 9066 con voti | scrivere e correggere il codice |
| MovieLens 1M | 1.000.209 | 6040 | circa 3700 con voti | esperimenti finali |

Il codice è lo stesso, cambia solo il file caricato. L'1M va provato appena ALS funziona, non a progetto finito. k e λ vanno scelti di nuovo sull'1M. Per lo scaling si confrontano tempi e memoria su dimensioni crescenti.

### Download

Il certificato di files.grouplens.org risultava scaduto (segnalazione di settembre 2026), quindi scarichiamo da Kaggle. Sono copie caricate da utenti: controllare nomi dei file e conteggi.

### File da usare

- `ratings`: `userId`, `movieId`, `rating` per il modello. `timestamp` si può ignorare (utile solo per uno split temporale).
- `movies`: titoli e generi, per leggere le raccomandazioni.
- Non servono: `links.csv`, `tags.csv`, `users.dat`.
- Nello zip c'è anche `u.data` (MovieLens 100K): **non unirlo a `movies.csv`**, gli ID dei film sono diversi.

### Caricamento

I file `.dat` sono file di testo con campi separati da `::` e senza intestazione.

```python
import pandas as pd

def load_data(name):
    if name == "small":
        ratings = pd.read_csv("data/ml-latest-small/ratings.csv")
        movies = pd.read_csv("data/ml-latest-small/movies.csv")
    elif name == "1m":
        ratings = pd.read_csv("data/ml-1m/ratings.dat", sep="::", engine="python",
                              names=["userId", "movieId", "rating", "timestamp"])
        movies = pd.read_csv("data/ml-1m/movies.dat", sep="::", engine="python",
                             names=["movieId", "title", "genres"], encoding="latin-1")
    else:
        raise ValueError("name deve essere 'small' oppure '1m'")
    return ratings, movies
```

Prima di costruire la matrice sparsa, rimappare gli ID a indici consecutivi da 0 (per esempio con `pd.factorize`).

## Prime fasi

1. Esplorare i dati: sparsità, distribuzione dei voti, voti per utente e per film.
2. Dividere i singoli voti in train, validation e test (es. 80/10/10) con seed fisso.
3. Gestire utenti e film assenti dal train (all'inizio si possono escludere dalla valutazione, dichiarando quanti voti sono).
4. Calcolare le baseline (media globale, per utente, per film) solo sul train.
5. Implementare ALS e verificarlo su una matrice sintetica di rango noto.
6. Passare ai dati veri.

## Riferimento sui dati

F. M. Harper, J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS, 5(4), 2015. doi:10.1145/2827872



# Workflow

## M1: preparare i dati
1. Carica i voti. Sono 100.836: questo utente ha dato questo voto a questo film.

2. Guarda come sono fatti. Nella tabella utenti × film il 98% delle celle è vuoto: sono quelle da indovinare.

3. Divide i voti in tre gruppi: train (80%) per imparare, validation (10%) per controllare, test (10%) per l'esame finale.

## M2: il metodo più semplice
4. Prova a indovinare con le medie. "Carla di solito dà 4, quindi darà 4 anche a questo film."

5. Controlla quanto sbaglia sulla validation: la media migliore sbaglia di 0,947 stelle.

## M3: costruire ALS
6. L'idea. Ogni utente e ogni film riceve qualche numero che ne riassume i gusti o le caratteristiche.

7. Come trova i numeri. Parte da numeri a caso per i film, calcola gli utenti, ricalcola i film, e ripete finché non cambia quasi più nulla.

8. Verifica che funzioni su una tabella inventata di cui conosciamo le risposte.

## M4: regolare ALS
9. Due manopole: k (quanti numeri usare) e λ (quanto essere prudenti).

10. Prova 30 combinazioni e controlla ciascuna sulla validation.

11. Tiene la migliore: k = 2, λ = 3.

12. Il risultato: sbaglia di 0,878 stelle, meglio delle medie.

## Estensione: ALS con bias (nuovo)
13. Il problema. Carla dà 5 a un film. È perché ama quel genere, perché dà voti alti a tutto, o perché il film piace a tutti? ALS mescola le tre cose negli stessi numeri.

14. L'idea. Separarle, aggiungendo due numeri:

bias dell'utente: quanto è generoso o severo;
bias del film: quanto piace in generale.
Il voto previsto diventa: media globale + bias utente + bias film + gusti.

15. Come trova i bias. Come al passo 7. Quando calcola i numeri di Carla, calcola insieme anche il suo bias; quando calcola quelli di un film, anche il bias del film.

16. Verifica che funzioni, di nuovo su una tabella inventata.

17. Regola di nuovo le manopole, perché ora i bias fanno parte del lavoro. Vince k = 1, λ = 5: basta un solo numero per i gusti.

18. Riparte 5 volte. ALS comincia da numeri a caso, e a volte si ferma troppo presto. Quindi lo lancia 5 volte, con e senza bias, e tiene la volta riuscita meglio sul train.

19. Confronta tutti i metodi sulla validation:

| Metodo |	Di quanto sbaglia |
|---|---|
|Media migliore |	0,947 |
|ALS|	0,879|
|Solo bias, senza gusti|	0,863|
|ALS con bias|	0,850|
(ALS passa da 0,878 a 0,879 perché al passo 18 viene riaddestrato.)

20. La conclusione. Separare generosità, qualità del film e gusti aiuta. Con così pochi voti, i primi due contano perfino più dei gusti; nel dataset grande succede il contrario.