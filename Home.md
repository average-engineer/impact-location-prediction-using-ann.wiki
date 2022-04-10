# Impact Location Prediction using Deep Learning with the aid of Convolutional Neural Network (CNN)
<div align="center">Ashutosh Mukherjee<sup>1</sup>, Neel Savla<sup>2</sup>, Raj Khamkar<sup>2</sup>, and Vibhav Singhal<sup>2</sup>
<br/>
<sup>1</sup>Computer Aided Conception and Production in Mechanical Engineering, RWTH Aachen University, Aachen, Germany<br/>
<sup>2</sup>Management and Engineering in Computer Aided Mechanical Engineering, RWTH Aachen University, Aachen, Germany  <br/>

**Abstract** </div>
It has become more important than ever to build highly sustainable systems and structures. One technique to warrant the safety and durability of any structure without over-engineering the components, is to have a continuous health monitoring system that can sense any alarming peripheral impact which could lead to significant damage at later stages of the structure's life. This study aims to predict impact location from piezoelectric sensor data placed symmetrically on the study specimen using Artificial Neural Network (ANN). This can then be implemented in operation in order to, monitor the structural health of static as well as dynamic structures.<br/>  
***Keywords---*** deep learning, convolutional neural network,
structural health monitoring system, architecture comparison, balanced
data

## Introduction

To facilitate sustainability on all fronts, the next generation of
machines and structures must be more robust and long-lasting. This can
be achieved by a continuous health monitoring system. The prediction of
an impact location on a static or a dynamic system by a foreign object
constitutes the basic purpose of a structural health monitoring
system[1][2]. The solution to the problem entails obtaining
vibrational sensor data that is fed to a computationally intelligent
system capable of predicting the site of the impact relative to the
system thus, keeping a log of the stresses developed in the structure
over the period of its operation due to such impacts. In this research
project, we aim to create, compare and identify an optimum
computationally intelligent system between Convolutional Neural Network
(CNN)[3], Recurrent Neural Network (RNN)[4] and Feed Forward Neural
Network (FFNN)[5] to predict the location of the site of impact on the
structure under observation.

For the purpose of this research project, vibration patterns generated
by a controlled impact caused by a steel ball of known size and dropped
from a specific height on an aluminium plate were recorded using four
symmetrically placed piezoelectric transducers. The
entire experiment was also simulated to generate numerical data which
along with the experimental data was then fed to the aforementioned
Artificial Neural Networks (ANN) for the prediction of impact site using
computational intelligence.


![Experimental_setup](https://github.com/average-engineer/impact-location-prediction-using-ann/blob/master/Report/Images/Experimental%20setup.png)


## Methods

For this study, regression models[6] were built to predict the X and Y
coordinates of the impact locations with respect to the mutually set
origin of the experimental setup consisting four piezoelectric
transducers using FFNN, RNN and CNN. Models were compared on prediction
accuracy and variation of each model by training them on numerically
simulated and experimental data. All the three architectures were tested
on a prediction dataset where the impact coordinates were initially
unknown and were made available later for validation purposes. The best
suited neural network model was then further extended to check the
prediction accuracy of the X and Y position of impact using independent
neural networks as compared to a single neural network model. Further
optimisation of the selected model was then performed by balancing the
data in each quadrant for training the neural network. This workflow is
depicted in the flowchart below

![Flowchart](https://github.com/average-engineer/impact-location-prediction-using-ann/blob/master/Report/Images/Flowchart.png)

### Data preprocessing

The data received from the sensors needed to be preprocessed to filter
noise and extract relevant data corresponding to the impact. The sensor
data from experiments was trimmed between 50 points before and 300
points after the highest peak. The highest peak was considered as this
is the point at which the impact vibration reaches the sensor. The
isolated data was then normalised and further reduced to zero after the
highest peak point. The data was finally filtered using a
***Savitzky-Golay*** filter to eliminate noise from the processed data.
These preprocessed data was then restructured to suit the input of each
neural network.

### Comparison of the Architecture

**Convolutional Neural Network (CNN)**: The CNN consists of 3
convolution layers with 16, 32 and 64 filters respectively. The first
layer was activated using a ReLU function, whereas the next two layer
were activated using linear function. 1D convolution layers were used
for the project, as each sensor produces a one dimensional time series
data, and each sensor data is treated as a channel for the given impact
data. The final convolved data was passed to a dense hidden layer with
128 neurons which was then output into 2 neurons one each for X and Y
coordinate of the received data. A dropout layer and a callback function
were introduced into the model in order to avoid an overfit regression
model.

**Feed Forward Neural Network (FFNN)**: The FFNN used for this study
contains 4 layers with 2 hidden layers, the first hidden layer has 1000
neurons and the following hidden layer contains 326 neurons which was
then output into 2 neurons each for predicting the X and Y coordinates
for the provided input data. The hidden layers were activated using a
***Rectified Linear Unit (ReLU)*** function. Callback function was used
to monitor the mean squared error (**MSE**) of the model with a patience
of 5 in order to prevent overfitting of the model (similar callback
function was used for CNN as well).

**Recurrent Neural Network (RNN)**: The RNN requires some additional
preprocessing in order to input the time series in the optimal format. 1
recurrent layer with the LSTM cell type was used which has a state size
of 256 and the weights initializer set to ***HeUniform***. The layers
are bidirectional so that the time series can be read both, forwards and
backwards. This was followed by 3 dense layers with the ***tanh***
activation function whereas a ***sigmoid*** activation function has been
used for the recurrent layer. Callback functions similar to FFNN have
been used.

### Singular model compared to individual models

CNN provided the best results with minimal variation. This can be
attributed to the pattern and feature recognition capability of the
CNNs. The CNN architecture was further extended to predict X and Y
coordinates of impact location independently using individual NN models,
the more accurate of which was further optimised with data balancing.
Both the models to independently predict X and Y coordinates had 2,3 and
4 one dimensional filters in the 3 convolution layers used in them,
which was then connected to a dense layer with 16 neurons, that further
connects to a single output neuron to predict the corresponding impact
location coordinate. The model for X uses a kernel window of size
***(9,1)*** in the first convolution layer, as opposed to the model for
Y using a kernel window of ***(8,1)*** at the same position. On the
other hand, prediction using single NN model had a similar structure as
used initially while comparing with the FFNN and RNN models.

### Robustness check

The selected model was further optimised by balancing data in each
quadrant to be used for the training of the neural network. A total of
1024 data files (256 data files corresponding to each quadrant) were
available for the training of the NN. Balancing the data helped in
reducing the bias of the model towards a specific quadrant such that, it
had a fairly constant mean absolute error over all the four quadrants
under study.

## Results

Mean absolute error (MAE) was selected as a comparison criteria for
different neural network architectures being studied. In CNN, the model
was able to predict the impact location with a fairly low MAE, as
compared to other architectures. RNN on the other hand had a complex
structure, resulting in longer training times. Even then the MAE for RNN
was more than double of the other two models used in this study. CNN and
FFNN had similar MAE values and so to further compare these two models
the mean squared error (MSE) and root mean squared error (RMSE) were
also calculated. The RMSE value indicates the variation of the model.
Based on the results of FFNN and CNN it was observed that the former had
a higher variance as compared to the latter. The error metrics for all
the three models are tabulated below


| **NN Model** | **MSE** *(mm<sup>2</sup>)*| **MAE** *(mm)*| **RMSE** *(mm)*|
| ------ | ------ | ------ | ------ |
|  *Feed Forward Neural Network*| 470.5735 | 15.5867 | 21.6927 |
|  *Convolutional Neural Network*| 234.6247 | 10.3214 | 15.3174 |
|  *Recurrent Neural Network*| 1079.8892 | 25.7841 | 32.8616 |

Further extensions of CNN with single and independent models were tested
for individual coodrinate's prediction accuracy. The variation in the
prediction of the impact location as compared to the desired location
with both the CNN models can be seen in the graph plotted below, which plots the desired and
predicted coordinates for X and Y independently. Both the graphs are
closely overlapping for single CNN model as compared to independent CNN
models, indicating a high accuracy of impact location prediction using
the selected CNN model (built on single CNN to predict both the X and Y
coordinates).

![Single_CNN_prediction](https://github.com/average-engineer/impact-location-prediction-using-ann/blob/master/Report/Images/Single%20CNN%20prediction.png)

![Double_CNN_prediction](https://github.com/average-engineer/impact-location-prediction-using-ann/blob/master/Report/Images/Double%20CNN%20prediction.png)

The robustness check was carried out on the better performing CNN (with
single NN architecture). Using balanced data as well as data with
0.75and 0.5skewness for training, the robustness of the models was
tested. The results of the robustness check are tabulated with the
corressponding **MSE** and **MAE** values in the table below

| **Degree of Skewness** | **0\%(Balanced Data)** | **75\%(Trained on Q2 Data)** | **50\%(Trained on Q2 and Q4 Data)** |
| ------ | ------ | ------ | ------ |
|**MSE** *(mm<sup>2</sup>)*| 234.62 | 500.96 | 396.34 |
|**MAE** *(mm)*| 10.32 | 18.53 | 15.06 |


## Discussion

The results of this study reveal that CNN can be used to predict impact
location by measuring the impact vibrations using piezoelectric
transducers. CNNs are the best suited NNs to use with such vibrational
data, as it is capable of recognizing patterns from the data received
from the sensor. CNNs are also able to neglect noise in the data passed
to it making it more suitable for use in operation, as it would require
minimal data pre-processing. Additionally, the use of this impact
vibration data can also be extended to calculate the intensity of
impact, which when coupled with the impact location co-ordinate can be
further used to calculate stresses generated and stored in the structure
over the period of its operation. This would help to continuously
monitor the structural health of the system. Thus, enabling us to take
preventive measures as soon as an alarm is triggered as a result of
detection of deterioration in the structural health/integrity of the
system.

## Conclusion

The study carried out here shows the best fit deep learning model for
the prediction of impact position from the sensor data corresponding to
it. A CNN using single NN model to predict both the X and Y co-ordinate
simultaneously is the best fit ANN for such use case scenario. This is
further optimised by training the NN model on balanced data in order to
reduce the bias of the model towards any given quadrant. The robustness
of the model is checked by training it with data containing no data from
any one of the quadrant. From the robustness check it is observed that
even when the network is trained with data from only one quadrant, it is
still able to predict the impact position with an RMSE of $19.585 mm$
indicating a low variance.

## Bibliography
[1] 9 Gaurav Duggal, Venu Gopal Annamdas and Saurab Verma, *\"Application of
Neural Networks for PiezoelectricSensor based Strength Monitoring of
Concrete Cube\"* in Proc. of Int. Conf. on Advances in Design and
Construction of Structures, 2012, doi : 02.ADCS.2012.1.518

[2] Lopes V, Park G, Cudney HH, Inman DJ. *Impedance-Based Structural Health
Monitoring with Artificial Neural Networks.* Journal of Intelligent
Material Systems and Structures. 2000;11(3):206-214.
doi:10.1106/H0EV-7PWM-QYHW-E7VF

[3] Iuliana Tabian 1, Hailing Fu 2, and Zahra Sharif Khodaei , *\"A
Convolutional Neural Network for Impact Detection and Characterization
of Complex Composite Structures\"*, Sensors, 19, 4933, Nov.12, 2019, doi
: 10.3390/s19224933

[4] Asteris, P.G.; Roussis, P.C.; Douvika, M.G. *Feed-Forward Neural Network
Prediction of the Mechanical Properties of Sandcrete Materials.* Sensors
2017, 17, 1344. https://doi.org/10.3390/s17061344

[5] 1\. Nguyen VQ, Anh TN, Yang H-J. *Real-time event detection using
recurrent neural network in social sensors.* International Journal of
Distributed Sensor Networks. June 2019. doi:10.1177/1550147719856492

[6] Tan, T.-H.; Lin, Y.-T.; Chang, Y.-L.; Alkhaleefah, M. *Sound Source
Localization Using a Convolutional Neural Network and Regression Model.*
Sensors 2021, 21, 8031. https://doi.org/10.3390/s21238031


