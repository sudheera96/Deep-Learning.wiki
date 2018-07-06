# Self Organizing Maps(SOM)
SOM also called as **Kohonen Self Organizing Maps**. SOM used for dimensionality reduction. Interesting application of SOM is astronomy.


![image](http://matias-ck.com/mlz/_images/scheme2.png)

![image](https://image.slidesharecdn.com/somchuc-110117091410-phpapp01/95/sefl-organizing-map-9-728.jpg?cb=1295255891)

So it is the unsupervised data. It takes the countries which all similar so all of them is learned on its own.

![image](https://sites.google.com/site/cartographyts/_/rsrc/1447327883612/exercises/exercise-3/Schermafbeelding%202015-11-12%20om%2012.34.27.png?height=251&width=400)

so if keep on them on map. we can identify those countries according to criteria of data.

## Applications
* Speech recognition
* Control of robot arms
* Image compression
* Sentence understanding

# How do SOM learns?
![image](http://www.mperfect.net/aisompic/somStructure.jpg)

output SOM will be 2D. In SOM there is no activation function. Weights are the characteristics of the output nodes. consider 3 input nodes are connected to one map node. Then weight of each input node is taken as the array of characteristics to that map node with coordinates of the input nodes.i.e n input nodes is the n characteristics of the output map node.So this is core of the SOM. So by this we calculate distance between node 1 and row number one. Value should be between 0 and 1. In this algorithm all the inputs will be between 0 and 1. Similarly we calculate all the distances from nodes weights to row number one. Then we consider smallest value distance.so it is best watch for the row number one. Then weights are updated then again distance is measured and dragged near to its closer. Similarly all rows are checked and makes itself a SOM.
![image](https://upload.wikimedia.org/wikipedia/commons/thumb/9/91/Somtraining.svg/500px-Somtraining.svg.png)

The SOM become more accurate if we go for more iterations.
# Important To know
* SOM's retain topology of input set
* SOM's reveal correlations that are not easily identified
* SOM's classify data without supervision
* No target vector so no backpropagation
* No lateral connections between the output nodes.(no neural connections i.e no activation function)

[**Live SOM example**](http://www.ai-junkie.com/ann/som/som1.html)

# Part 1 - Identify the Frauds with the Self-Organizing Map

## Importing the libraries
````
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
````
## Importing the dataset
````
dataset = pd.read_csv('Credit_Card_Applications.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values
````
## Feature Scaling
````
from sklearn.preprocessing import MinMaxScaler
sc = MinMaxScaler(feature_range = (0, 1))
X = sc.fit_transform(X)
````
## Training the SOM
````
from minisom import MiniSom
som = MiniSom(x = 10, y = 10, input_len = 15, sigma = 1.0, learning_rate = 0.5)
som.random_weights_init(X)
som.train_random(data = X, num_iteration = 100)
````
## Visualizing the results
````
from pylab import bone, pcolor, colorbar, plot, show
bone()
pcolor(som.distance_map().T)
colorbar()
markers = ['o', 's']
colors = ['r', 'g']
for i, x in enumerate(X):
    w = som.winner(x)
    plot(w[0] + 0.5,
         w[1] + 0.5,
         markers[y[i]],
         markeredgecolor = colors[y[i]],
         markerfacecolor = 'None',
         markersize = 10,
         markeredgewidth = 2)
show()
````
## Finding the frauds
````
mappings = som.win_map(X)
frauds = np.concatenate((mappings[(8,1)], mappings[(6,8)]), axis = 0)
frauds = sc.inverse_transform(frauds)

````
# Artificial Neural Networks (ANN) work

Artificial Neural Networks (ANN) were supposed to replicate the architecture of the human brain, yet till about a decade ago, the only common feature between ANN and our brain was the nomenclature of their entities (for instance – neuron). These neural networks were almost useless as they had very low predictive power and less number of practical applications.
![image](https://www.analyticsvidhya.com/wp-content/uploads/2014/10/flowchart-ANN.png)

ANN operates on something referred to as Hidden State. These hidden states are similar to neurons. Each of these hidden state is a transient form which has a probabilistic behavior. A grid of such hidden state act as a bridge between the input and the output.

# Part 2 - Going from Unsupervised to Supervised Deep Learning
So we need the dependent variable.

## Creating the matrix of features
Here we are not including customer id because we need the probabilities of fraud.
````
customers = dataset.iloc[:, 1:].values
````

## Creating the dependent variable
We initialized entire data with zeros of customer id then we extracted fraud from them by giving 1 as the value.
````
is_fraud = np.zeros(len(dataset))
for i in range(len(dataset)):
    if dataset.iloc[i,0] in frauds:
        is_fraud[i] = 1
````
## Feature Scaling
````
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
customers = sc.fit_transform(customers)
````
## Part 2 - Now let's make the ANN!

## Importing the Keras libraries and packages
````
from keras.models import Sequential
from keras.layers import Dense
````
## Initialising the ANN
````
classifier = Sequential()
````
## Adding the input layer and the first hidden layer
````
classifier.add(Dense(units = 2, kernel_initializer = 'uniform', activation = 'relu', input_dim = 15))
````
## Adding the output layer
````
classifier.add(Dense(units = 1, kernel_initializer = 'uniform', activation = 'sigmoid'))
````
## Compiling the ANN
````
classifier.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])
````
## Fitting the ANN to the Training set
````
classifier.fit(customers, is_fraud, batch_size = 1, epochs = 2)
````
## Predicting the probabilities of frauds
````
y_pred = classifier.predict(customers)
y_pred = np.concatenate((dataset.iloc[:, 0:1].values, y_pred), axis = 1)
y_pred = y_pred[y_pred[:, 1].argsort()]
````
