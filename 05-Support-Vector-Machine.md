# Support Vector Machines (SVM): Comprehensive Mathematical Theory

This documentation provides a deep dive into the geometric and algebraic foundations of Support Vector Machines, progressing from basic hyperplanes to the Dual Lagrangian and the Kernel Trick.

## 1. The Geometry of the Hyperplane
The objective of an SVM is to identify the optimal hyperplane in an $n$-dimensional feature space that separates two classes labeled $y \in \{+1, -1\}$.

*   **Hyperplane Definition**: Defined by the equation $\vec{w} \cdot \vec{x} + b = 0$, where $\vec{w}$ is the weight vector (orthogonal to the plane) and $b$ is the bias (offset).
*   **Decision Rule**: For any input vector $\vec{x}$, the classifier predicts the label based on the sign of the function $f(\vec{x}) = \text{sign}(\vec{w} \cdot \vec{x} + b)$.

## 2. Margin Maximization and Constraints
To achieve maximum separation, we define two parallel "boundary" lines that pass through the closest points of each class, known as **Support Vectors**.

*   **Canonical Constraints**: We scale the parameters such that:
    *   $\vec{w} \cdot \vec{x}_+ + b = 1$ (Positive boundary)
    *   $\vec{w} \cdot \vec{x}_- + b = -1$ (Negative boundary)
*   **The Margin ($M$)**: The distance between these boundaries is calculated by projecting the difference between support vectors $(\vec{x}_+ - \vec{x}_-)$ onto the unit normal $\frac{\vec{w}}{\|\vec{w}\|}$:
    $$M = (\vec{x}_+ - \vec{x}_-) \cdot \frac{\vec{w}}{\|\vec{w}\|} = \frac{2}{\|\vec{w}\|}$$

## 3. The Optimization Problem
Maximizing the margin $M$ is mathematically equivalent to minimizing the denominator $\|\vec{w}\|$. To simplify the calculation of derivatives, we transform this into a Quadratic Programming (QP) problem:

*   **Objective Function**: $\min \frac{1}{2}\|\vec{w}\|^2$
*   **Subject to**: $y_i(\vec{w} \cdot \vec{x}_i + b) - 1 \ge 0$ for all training points $i$

## 4. Lagrangian Duality and the Dual Problem
Because this is a constrained optimization problem, we use **Lagrange Multipliers** ($\alpha_i$) to find the stationary points.

### The Lagrangian Function ($L$)
$$L = \frac{1}{2}\|\vec{w}\|^2 - \sum_{i=1}^{n} \alpha_i [y_i(\vec{w} \cdot \vec{x}_i + b) - 1]$$

### Partial Derivatives
To minimize $L$, we take partial derivatives with respect to our primary variables and set them to zero:
*   **$\frac{\partial L}{\partial \vec{w}} = 0 \implies \vec{w} = \sum \alpha_i y_i \vec{x}_i$**: This shows the weights are a linear combination of training data.
*   **$\frac{\partial L}{\partial b} = 0 \implies \sum \alpha_i y_i = 0$**: This ensures class balance across multipliers.

### The Dual Solution
Substituting these back into $L$ yields the **Dual Formulation**, which shifts the focus from finding $\vec{w}$ to finding the multipliers $\alpha_i$:
$$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j)$$

## 5. Non-Linear Separation and The Kernel Trick
Linear boundaries fail for problems like **XOR**. We solve this by mapping vectors to a higher-dimensional space where they become linearly separable.

*   **Transformation $T(\vec{x})$**: A mapping from low to high dimension.
*   **The Kernel Trick**: Calculating high-dimensional dot products $T(\vec{x}_i) \cdot T(\vec{x}_j)$ is computationally expensive. Instead, we use a Kernel Function $K(\vec{x}_i, \vec{x}_j)$ that returns the same result using only the original coordinates.
*   **Classification of Unknown Vector ($\vec{u}$)**:
    $$f(\vec{u}) = \sum \alpha_i y_i K(\vec{x}_i, \vec{u}) + b$$

> **Tutor Insight**: The beauty of the Dual Formulation is that the training data only enters the calculation as a **dot product**. This is exactly what makes the "Kernel Trick" possible—we don't need to know the coordinates in the high-dimensional space, just how "similar" points are to each other.

---
# Support Vector Machines (SVM): From Geometry to Kernels

Support Vector Machines are powerful supervised learning models used for binary classification. They work by finding the "optimal" hyperplane that separates two classes with the maximum possible margin.

## 1. Geometric Intuition and the Hyperplane
The core goal of an SVM is to find a decision boundary (hyperplane) that separates data points of two classes (e.g., $+1$ and $-1$).

*   **The Hyperplane Equation**: In any $n$-dimensional space, the decision boundary is defined by:
    $$\vec{w} \cdot \vec{x} + b = 0$$
*   **Weight Vector ($\vec{w}$)**: This vector is always orthogonal (perpendicular) to the hyperplane and determines its orientation.
*   **Bias ($b$)**: This scalar determines the offset of the hyperplane from the origin.



## 2. Margins and Support Vectors
Not all separating lines are equal. SVM seeks the "Maximum Margin Hyperplane" to ensure better generalization on unseen data.

*   **The Margin ($M$)**: The distance between the decision boundary and the closest data points from either class.
*   **Support Vectors**: These are the critical data points that lie exactly on the margin boundaries. They are the only points that "support" or define the position of the hyperplane.
*   **Canonical Constraints**: For mathematical convenience, we scale $\vec{w}$ and $b$ such that for support vectors:
    *   $\vec{w} \cdot \vec{x}_+ + b = 1$ (Positive support vectors)
    *   $\vec{w} \cdot \vec{x}_- + b = -1$ (Negative support vectors)



## 3. Mathematical Optimization (The Width Formula)
To maximize the margin, we must first define its width mathematically.

*   **Deriving Width**: By projecting the vector difference between a positive and negative support vector onto the unit normal vector $\frac{\vec{w}}{\|\vec{w}\|}$, we find the margin width $M$:
    $$M = \frac{2}{\|\vec{w}\|}$$
*   **The Objective**: Maximizing $\frac{2}{\|\vec{w}\|}$ is mathematically equivalent to minimizing $\|\vec{w}\|$.
*   **Quadratic Programming**: To make the optimization smoother for derivatives, we minimize:
    $$\min_{\vec{w}, b} \frac{1}{2}\|\vec{w}\|^2$$
    subject to the constraint: $y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1$ for all $i$.



## 4. Lagrange Multipliers and the Dual Problem
When constraints are involved, we use **Lagrange Multipliers** ($\alpha_i$) to solve the optimization.

*   **Lagrangian ($L$)**:
    $$L = \frac{1}{2}\|\vec{w}\|^2 - \sum \alpha_i [y_i(\vec{w} \cdot \vec{x}_i + b) - 1]$$
*   **Partial Derivatives**: Setting derivatives to zero reveals two key properties of the optimal solution:
    1.  $\vec{w} = \sum \alpha_i y_i \vec{x}_i$ (The weights are a linear combination of support vectors).
    2.  $\sum \alpha_i y_i = 0$.
*   **The Dual Form**: Plugging these back in gives a formula that depends only on the **dot product** of vectors $(\vec{x}_i \cdot \vec{x}_j)$, which measures similarity.

## 5. The Kernel Trick (Non-Linear Cases)
Linear SVMs fail when data is not linearly separable (e.g., the XOR problem).

*   **Higher Dimensions**: We can transform data into a higher-dimensional space ($T(\vec{x})$) where a linear split is possible.
*   **The Trick**: Instead of performing expensive transformations, we use a **Kernel Function** $K(\vec{x}_i, \vec{x}_j)$ that directly calculates the dot product in that high-dimensional space:
    $$K(\vec{x}_i, \vec{x}_j) = T(\vec{x}_i) \cdot T(\vec{x}_j)$$
*   **Result**: This allows for complex, curved decision boundaries in the original space without the computational cost of extra dimensions.



> **Tutor Insight**: In your upcoming Data Science coursework, you will likely encounter the **RBF (Gaussian) Kernel**. Think of it as mapping your data to an infinite-dimensional space to find a perfect split!


