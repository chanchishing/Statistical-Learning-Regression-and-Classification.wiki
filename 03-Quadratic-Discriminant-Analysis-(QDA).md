## Quadratic Discriminant Analysis (QDA)

Quadratic Discriminant Analysis (QDA) further generalize LDA by removing LDA's assumption that the covariance $\Sigma$ is the same for all classes, QDA allows **each class can has its own covariance $\Sigma_k$** (Heteroscedasticity) 

Because $\Sigma$ become $\Sigma_k$ in QDA, $\Sigma_k$ terms in $\delta_k(x)$ of QDA cannot be  canceled out in the same manner as $\Sigma$ in the $\delta_k(x)$ of LDA, the $\delta_k(x)$ of QDA is:

$$
\begin{alignat*}{4}
&& \delta_k(x) &= - \dfrac{1}{2}x^T\Sigma_k^{-1}x + x^T\Sigma_k^{-1}\mu_k-\dfrac{1}{2}\mu_k^T\Sigma^{-1}\mu_k -\dfrac{1}{2}ln(|\Sigma_k|) +ln(\pi_k) && \\ 
\end{alignat*}
$$

Note the 1st term of the $\delta_k(x)$ involving the product of transpose the $x$ and itself ($x^T \cdot x$), which is analogous to squaring of scaler variable, the QDA $\delta_k(x)$ is a vector function in quadratic form and that is how QDA get its name.

Since QDA need to calculate the $\Sigma_k$ for each k, which is a $p x p$ matrix for a $p$ features dataset.  If we have many features ($d$) and class ($k$) but limited no. of samples, QDA will easily crash (Singular Matrix Error) or overfit. 