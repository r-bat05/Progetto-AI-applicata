# Modulo 3: recupero e generazione degli asset 3D

Data una descrizione in inglese, il modulo restituisce un `.glb` pronto per Blender (in metri, origine al centro della base). CLIP confronta la descrizione con il catalogo di Poly Haven: se lo score raggiunge la soglia si scarica il modello, altrimenti lo si genera con TripoSR. Gli errori producono un cubo di prova, senza eccezioni, e i risultati validi restano in cache.

## Dati e split

Il catalogo contiene 522 modelli di Poly Haven (CC0), con miniatura, nome, tag e descrizione. Ogni asset ha più testi (descrizione ripulita, nome con tag, nome, "a 3D model of a {name}"). Lo split 366/78/78 (train, validazione, test, seed 42) tiene le varianti dello stesso oggetto nella stessa parte, per evitare leakage.

Abbiamo generato 140 query: validazione e test ne hanno ciascuno 50 con almeno un asset corretto e 20 su oggetti assenti dal catalogo.

## Modello e addestramento

Usiamo CLIP ViT-B/32 (OpenCLIP, pesi `laion2b_s34b_b79k`): lo score è la similarità coseno tra testo e miniatura, cercata su tutti i 522 asset. Il fine-tuning addestra solo le proiezioni di immagine e testo e `logit_scale` (655.361 parametri), con InfoNCE simmetrica in cui le varianti presenti nel batch non fanno da negativi. Parametri: AdamW, learning rate 1e-5, weight decay 0,01 sulle matrici, batch 32, 20 epoche, CPU, un testo casuale per asset a ogni epoca. L'epoca è scelta solo sulla validazione (Recall@5 medio di query e gruppi di varianti, poi Recall@1): la **8**.

![Loss di train e validazione](../metrics/loss_curve.svg)

La loss di validazione scende da 0,193 a 0,141; quella di train è rumorosa perché il testo cambia a ogni epoca. Dopo l'epoca 8 il Recall@5 sulle query cala da 92% a 88% anche se la loss continua a scendere: per questo la scelta si basa sul recall.

## Risultati del retrieval

Recall@1 / Recall@5 in percentuale. *Asset*: la descrizione deve ritrovare il proprio modello; *gruppi*: vale qualsiasi variante; *query*: frasi scritte a mano.

| Split | Testi (n) | Zero-shot | Fine-tuned |
|---|---|---|---|
| val | asset (78) | 71,8 / 92,3 | 73,1 / 96,2 |
| val | gruppi (78) | 75,6 / 93,6 | 76,9 / 97,4 |
| val | query (50) | 78,0 / 92,0 | 78,0 / 92,0 |
| test | asset (78) | 56,4 / 85,9 | 61,5 / 85,9 |
| test | gruppi (78) | 60,3 / 89,7 | 70,5 / 89,7 |
| test | query (50) | 78,0 / 90,0 | **84,0** / 90,0 |

Sul test migliora il Recall@1, non il Recall@5. Con il test esatto di McNemar sul primo risultato, il guadagno è significativo sui gruppi (9 casi guadagnati, 1 perso, p = 0,02), ma non sugli asset (5 e 1, p = 0,22) né sulle query (3 e 0, p = 0,25).

| Query migliorata | Zero-shot | Fine-tuned |
|---|---|---|
| tall seat for a pub counter | `painted_wooden_stool` | `metal_stool_03` |
| rusty metal hospital cot without a mattress | `rusted_hacksaw` | `old_bed_frame` |
| old iron light for a city sidewalk | `security_light` | `street_lamp_02` |

## Soglia di confidenza

La soglia massimizza la balanced accuracy tra query presenti e assenti di validazione: **0,2540**. Il test serve solo a misurare l'errore.

| Split | Presenti accettate | Assenti rifiutate | Balanced acc. | AUC |
|---|---|---|---|---|
| val | 92% | 100% | 96,0% | 0,970 |
| test | 90% | 95% | 92,5% | 0,983 |

![Distribuzione degli score e soglia](../metrics/threshold.svg)

Sul test viene accettato un oggetto assente (lavagna bianca, abbinata a `projector_screen`) e vengono rifiutate 5 query presenti, tutte con il primo risultato corretto. La soglia dice se esiste qualcosa di simile, non se è l'oggetto giusto: circa il 18% delle query accettate punta a un asset sbagliato (per esempio un barile per un estintore).

## Dal catalogo al `.glb` e generazione

I modelli di Poly Haven sono glTF 1k impacchettati senza riesportare la geometria, così restano materiali e texture; due nodi aggiuntivi portano il pivot al centro della base. Per gli assenti: SD-Turbo (un passo, sfondo bianco, vista frontale), rimozione dello sfondo (rembg), TripoSR (risoluzione 256, colori per vertice). La mesh viene pulita, orientata, scalata con una tabella di altezze tipiche e controllata.

TripoSR ricostruiva il tappeto come una parete di 2 m: tappeti e moquette sono quindi lastre procedurali. Inoltre tre oggetti della scena di prova che superavano la soglia con un asset sbagliato (lampada, tappeto, monitor) sono forzati a TripoSR con una lista manuale.

## Test e tempi

Su 30 descrizioni, 14 usano Poly Haven, 16 TripoSR (tappeto incluso) e nessuna il cubo di prova: 81 controlli superati, 0 errori, 1 avviso. L'integrazione con il Modulo 1 in Blender 5.3.1 (scrivania e lampada) supera 17 controlli: misure conservate e lampada appoggiata sul piano.

La ricerca su CPU richiede 6,3 s al primo avvio e poi 31 ms (mediana); la cache risponde in 0,2 ms; un download richiede circa 1 s. Su GPU T4 la generazione richiede circa 5,9 s per oggetto, con un picco di 4,15 GB di VRAM.

## Limiti

- **Valutazione:** poche query (un errore vale 2 punti sulle presenti, 5 sulle assenti); non abbiamo provato altri learning rate né lo sblocco dell'ultimo blocco; la ricerca include gli asset di train.
- **Catalogo:** il fronte dei modelli non viene corretto e le dimensioni possono differire da quelle dichiarate. "wooden desk" restituisce una scrivania di metallo.
- **TripoSR:** il lato nascosto è stimato, i colori sono spenti e le parti sottili possono rompersi. Il frigorifero generato è inutilizzabile; tostapane, skateboard e bidone hanno dimensioni sospette. I test verificano file e pivot, non la forma.
- **Uso:** senza GPU servono oggetti già in cache; senza rete un asset non scaricato diventa il cubo dopo almeno 30 s. La soglia vale solo per i pesi con cui è stata calcolata.
