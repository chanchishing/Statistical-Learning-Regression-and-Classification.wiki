## Logistic Regression

### MLE Model

The Sigmoid function, write as $h_\beta(x)$, give us the probability that a specific observation $x$ belong to class 1:

$$
P(y=1|x;\beta)=h_\beta(x)=\dfrac{1}{1+e^{-\beta^Tx}}
$$

Since there is only two classes {1,0}

$$
\begin{alignat*}{4}
&& P(y=0|x;\beta) & =1 - h_\beta(x)  &&\\
&&  & =1 - \left( \dfrac{1}{1+e^{-\beta^Tx}} \right) &&\\
\end{alignat*}
$$

Since target $y$ is $1$ or $0$ only, it is a Benoni Distribution, plug the Sigmoid function into PMF of Benoni:

$$
P(y|x)=h_\beta(x)^y(1 - h_\beta(x))^{1-y}
$$

For $m$ training examples and assume independence in the dataset, the total likelihood $L$ is

$$
L(\beta)= \prod_{i=1}^{m} h_\beta(x_i)^{y_i}(1 - h_\beta(x_i))^{1-y_i}
$$

Therefore the log-likelihood is

$$
l(\beta)= \sum_{i=1}^{m}  \left[ y_i log(h_{\beta}(x_i)) + (1-y_i) log(1-h_\beta(x_i)) \right]
$$

There is no close-form derivative for $l(\beta)$ of logistic regression, the MLE is solved by numerical methods such as Gradient Descent for the optimal $\beta$.  For computational stability and solving a "maximize" optimization algorithm of "descent" algorithm, $l(\beta)$, is write as $J(\beta)$ with some minor modification.

$$
\begin{alignat*}{4}
&&J(\beta) &=-l(\beta) &&\\
&&         &= - \dfrac {1}{m} \sum_{i=1}^{m}  \left[ y_i log(h_{\beta}(x_i)) + (1-y_i) log(1-h_\beta(x_i)) \right] &&\\
\end{alignat*}
$$



### L2 Regularization

if the no. of and/or the magnitude og  $\beta$'s in a model is large, MLE may create a "perfect" decision boundary and learn the noise from the data. This leads to high variance (overfitting).  L2 Regularization solves this by adding a "penalty" to for large coefficients.