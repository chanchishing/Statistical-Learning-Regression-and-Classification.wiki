### Logistic Regression

#### MLE Model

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
l(\beta)= \sum_{i=1}^{m}  \left[ y_i log(h_{\beta(x_i)}) + (1-y_i) log(1-h_\beta(x_i)) \right]
$$

