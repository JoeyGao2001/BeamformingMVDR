# BeamformingMVDR

This project studies a deep learning based solution for the MVDR beamforming optimization problem. A uniform linear array is used to construct the array signal model. The traditional MVDR optimization solution is first obtained, and then a deep neural network is trained to approximate the mapping from the covariance matrix and direction information to the optimal beamforming weights.

## Project Structure

```
BeamformingMVDR
├─ beamforming_dnn_mvdr.py
├─ beamforming_dnn_mvdr_improved.py
├─ results
│  ├─ loss_curve_improved.png
│  ├─ beam_pattern_comparison_improved.png
│  ├─ dnn_beam_pattern_improved.png
│  ├─ mvdr_beam_pattern_improved.png
│  └─ test_result_improved.txt
├─ report
│  ├─ Engineering_Optimization_MVDR_DNN_Report.tex
│  └─ Engineering_Optimization_MVDR_DNN_Report.pdf
├─ requirements.txt
└─ README.md
```

## Method

The MVDR beamforming optimization problem is formulated as:

$$
\min_w w^H R w
$$

subject to:

$$
w^H a(\theta_0)=1
$$

where (R) is the covariance matrix, (w) is the beamforming weight vector, and (a(\theta_0)) is the steering vector of the target direction.

The analytical MVDR solution is:

$$
w_{\mathrm{MVDR}}=
\frac{R^{-1}a(\theta_0)}
{a^H(\theta_0)R^{-1}a(\theta_0)}
$$

A DNN is then trained to approximate the optimal mapping:

$$
(R,\theta_0,\theta_i) \rightarrow w_{\mathrm{MVDR}}
$$

## Test Scenario

| Parameter                | Value          |
| ------------------------ | -------------- |
| Number of array elements | 8              |
| Element spacing          | 0.5 wavelength |
| Target direction         | 10 degrees     |
| Interference direction   | -30 degrees    |
| SNR                      | 10 dB          |
| INR                      | 25 dB          |

## Results

The improved DNN model achieves the following results:

| Metric                    | Value        |
| ------------------------- | ------------ |
| Weight MSE                | 1.258365e-03 |
| DNN target response       | 1.000000     |
| DNN interference response | -27.38 dB    |
| Beam pattern RMSE         | 8.373741     |

## Run

Install dependencies:

`pip install -r requirements.txt`

Run the improved simulation:

`python beamforming_dnn_mvdr_improved.py`

The generated figures and numerical results will be saved in the results folder.

## Report

The course report is provided in the `report` folder, including both the LaTeX source file and the compiled PDF file.
