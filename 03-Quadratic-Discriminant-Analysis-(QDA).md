## Quadratic Discriminant Analysis (QDA)

Quadratic Discriminant Analysis (QDA) further generalize LDA by removing LDA's assumption that the covariance $\Sigma$ is the same for all classes, QDA allows **each class can has its own covariance $\Sigma_k$** (Heteroscedasticity) 


$$
\begin{alignat*}{4}
&& \delta_k(x) &= x^T\Sigma^{-1}\mu_k-\dfrac{1}{2}\mu_k^T\Sigma^{-1}\mu_k+ln(\pi_k) && \\ 
\end{alignat*}
$$


