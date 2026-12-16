# COE305 – Machine Learning: ANN, SVM and CNN Experiments

Practical Project II for COE305 (Machine Learning), İstinye University, Fall 2026–2027.
The project compares neural-network, support-vector-machine and convolutional-network settings through controlled experiments, and explains both successful and unsuccessful results.

**Author:** Mert Can Yıldırım

| Task | Dataset | What is compared |
|---|---|---|
| 1 – ANN | Dry Bean (7 classes), Concrete Compressive Strength (regression) | depth, width, ReLU/sigmoid/tanh, dropout |
| 2 – SVM | Ionosphere (binary) | five kernels, effect of *C* and γ, feature selection vs. PCA |
| 3 – CNN | MNIST (10,000 images) | depth, filter count, alternative heads (ANN, SVM, Random Forest) on frozen CNN features |

## Results (test set)

Models were selected on validation data only; the test set was used once, after selection.

| Dataset | Selected model | Test result |
|---|---|---|
| Dry Bean | ANN 3: 128–128, ReLU | accuracy 0.926, macro-F1 0.937 |
| Concrete | ANN 5: 64–64, tanh | RMSE 5.86 MPa, R² 0.868 |
| Ionosphere | SVM: RBF, C = 10, 8 features (mutual information) | accuracy 0.914, macro-F1 0.901 |
| MNIST | CNN 2 (16-32-64) features + SVM | accuracy 0.977, macro-F1 0.977 |

Main findings:
- Extra layers did not help on tabular data, but on images they enlarged the receptive field and made the largest difference.
- The model with the best training score was repeatedly not the best on validation data (e.g. RBF SVM with γ = 1: 100 % training, 67 % validation accuracy).
- Dropout closed the training–validation gap on Concrete and still made predictions worse.
- An SVM on frozen CNN features made the fewest errors of the four classification heads; a larger ANN head gave no improvement.

![CNN architectures](figures/t3_arch.png)

## Repository contents

| Path | Content |
|---|---|
| `COE305_Project2.ipynb` | Complete code with executed outputs, tables, figures and written interpretation |
| `COE305_Project2_Report.pdf` | Report: methodology, results, interpretation, unsuccessful attempts, conclusions |
| `data/` | Local copies of the three UCI datasets (MNIST is downloaded automatically) |
| `figures/` | All figures produced by the notebook |
| `results/results.json` | Every reported number, saved by the notebook |

## Method

- One fixed 60/20/20 train/validation/test split per dataset (seed 42, stratified for classification), identical for all compared models; no cross-validation.
- Exact duplicate rows removed before splitting; scaling, feature selection and PCA fitted on training data only.
- All networks: Adam (initial learning rate 0.001) with `ReduceLROnPlateau` on validation loss (factor 0.5, patience 5, minimum 1e-6); fixed batch size and epoch budget within each comparison.
- Neural networks repeated with several weight seeds on the same split, to separate real differences from initialisation noise.

## Running the notebook

```bash
pip install -r requirements.txt
jupyter notebook COE305_Project2.ipynb
```

The notebook reads the UCI datasets from `data/` and downloads MNIST (`mnist.npz`, 11 MB) from the official Keras URL on the first run; any missing dataset is downloaded from its official source. A complete run takes about 70 minutes on a 2-core CPU; set `RUN_SEED_STUDY = False` in the first code cell to skip the repeated-seed experiments and save about 45 minutes. Results are deterministic on the same machine.

Tested with Python 3, TensorFlow 2.22, Keras 3.16, scikit-learn 1.9, NumPy 2.5.

## Data sources

- Dry Bean – Koklu & Özkan (2020), UCI Machine Learning Repository, [doi:10.24432/C50S4B](https://doi.org/10.24432/C50S4B), CC BY 4.0
- Concrete Compressive Strength – Yeh (1998), UCI Machine Learning Repository, [doi:10.24432/C5PK67](https://doi.org/10.24432/C5PK67), CC BY 4.0
- Ionosphere – Sigillito et al. (1989), UCI Machine Learning Repository, [doi:10.24432/C5W01B](https://doi.org/10.24432/C5W01B), CC BY 4.0
- MNIST – LeCun, Cortes & Burges; 1,000 images per class sampled from the original training set
