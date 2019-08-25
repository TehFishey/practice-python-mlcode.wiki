A somewhat crude implementation of a neural network class (along with some support classes/functions) using numpy.

***

Example use:

\# Declare training set as a pair of numpy arrays - X for input/observations, Y for output.<br/>
\# In this case, let's say we have have two fields that give us some data about a pair of students (X)<br/>
\# and some test scores for those students (Y)<br/>

`X1 = np.array(([2, 9], [1, 5]), dtype=float)`

`y1 = np.array(([92], [86]), dtype=float)`

\# Scaling the datasets so that they can be fed more easily into the network (the math is easier when numbers are all in the same range.)<br/>
\# Because the Y values are a percentile score (as opposed to simple relative values), we want to ensure that Y is locked to a range up to 100<br/>

`X1, y1 = nN_scale(X1, y1, Ymax=100)`

\# Instantiate a nNetwork object with 2 X-nodes, 1 Y-node, and three layers of 4, 6, and 4 hidden nodes.<br/>
\# The activation functions for each node is the sigmoid function/class.<br/>

`test1 = nNetwork(2,1,[4,6,4],sigmoid)`

\# Train the nNetwork through 10000 epochs (iterations).<br/>
\# Stop when the network's accuracy is adjusted by less than 1×10^−6 after an iteration.<br/>

`test1.train(X1, y1, 10000, rate=5, margin=0.000001)`

Approximate output (Varies based on random values @ initialization)

> Training for 10000 epochs at α=5:<br/>
> Epoch 1 SSq Loss: 0.029759544610151935<br/>
> Epoch 2 SSq Loss: 0.0075820907561206735<br/>
> Epoch 3 SSq Loss: 0.007223752346918432<br/>
> Epoch 4 SSq Loss: 0.007080652339499014<br/>
> Epoch 5 SSq Loss: 0.0070140909829356736<br/>
> Epoch 6 SSq Loss: 0.006980354045371058<br/>
> Epoch 7 SSq Loss: 0.006962294268862903<br/>
> Epoch 8 SSq Loss: 0.006952257752727859<br/>
> Epoch 9 SSq Loss: 0.006946525783197006<br/>
> Epoch 10 SSq Loss: 0.0069431819028205576<br/>
> Epoch 11 SSq Loss: 0.0069411956241100066<br/>
> Epoch 12 SSq Loss: 0.006939995230658026<br/>
> Epoch 13 SSq Loss: 0.006939995230658026<br/>
> Absolute margin of 1e-06 has been attained!<br/>
> Training Complete!<br/>

\# Run a test prediction using the X1 (training X set) values...<br/>

`test1.predict(X1)`

Approximate output:

> Predictions based on input array:<br/>
> [[1.         1.        ]<br/>
>  [0.5        0.55555556]]<br/>
> array([[1.  , 0.92],<br/>
>        [1.  , 0.86]])<br/>