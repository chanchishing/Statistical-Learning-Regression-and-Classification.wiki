### Logistic Regression

#### Binary Classification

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

Since target $y$ is $1$ or $0$ only, it is a Benoni Distribution:

$$
P(y|x)=h_\beta(x)^y(1 - h_\beta(x))^{1-y}
$$



