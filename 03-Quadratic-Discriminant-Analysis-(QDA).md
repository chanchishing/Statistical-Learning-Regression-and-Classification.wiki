## Quadratic Discriminant Analysis (QDA)

Quadratic Discriminant Analysis (QDA) further generalize LDA by removing LDA's assumption that the covariance $\Sigma$ is the same for all classes, QDA allows **each class can has its own covariance $\Sigma_k$** (Heteroscedasticity) 

Because $\Sigma$ become $\Sigma_k$ in QDA, $\Sigma_k$ terms in $\delta_k(x)$ of QDA cannot be  canceled out in the same manner as $\Sigma$ in the $\delta_k(x)$ of LDA, the $\delta_k(x)$ of QDA is:

$$
\begin{alignat*}{4}
&& \delta_k(x) &= - \dfrac{1}{2}x^T\Sigma_k^{-1}x + x^T\Sigma_k^{-1}\mu_k-\dfrac{1}{2}\mu_k^T\Sigma^{-1}\mu_k -\dfrac{1}{2}ln(|\Sigma_k|) +ln(\pi_k) && \\ 
\end{alignat*}
$$


