
***
# Support Vector Machines (SVM): Comprehensive Theory & Derivations

This module details the progression of SVMs from geometric intuition to high-dimensional non-linear classification. It emphasizes the formal mathematical derivations required for a Master’s level understanding of optimization.

## 1. Geometric Foundation: The Hyperplane
An SVM identifies an optimal hyperplane to separate two classes, labeled $y_i \in \{+1, -1\}$.

*   **Hyperplane Equation**: $\vec{w} \cdot \vec{x} + b = 0$.
*   **Weight Vector ($\vec{w}$)**: A vector perpendicular (orthogonal) to the hyperplane that defines its orientation. By definition, any two points $\vec{x}_1$ and $\vec{x}_2$ lying on the decision boundary satisfy $\vec{w} \cdot \vec{x}_1 + b = 0$ and $\vec{w} \cdot \vec{x}_2 + b = 0$. Subtracting these equations yields $\vec{w} \cdot (\vec{x}_1 - \vec{x}_2) = 0$; since the dot product of $\vec{w}$ and the vector lying along the plane $(\vec{x}_1 - \vec{x}_2)$ is zero, $\vec{w}$ must be orthogonal to the hyperplane.
*   **Bias ($b$)**: A scalar that determines the hyperplane's offset from the origin.
*   **Decision Function**: For any vector $\vec{x}$, the classifier predicts the label based on $f(\vec{x}) = \text{sign}(\vec{w} \cdot \vec{x} + b)$.

## 2. Derivation of the Margin Width ($M$)
To find the "maximum margin," we must first define the width $M$ as a function of our parameters.

### Step 1: Support Vector Boundaries
We define two boundary hyperplanes (the "gutters") such that the closest points (Support Vectors) satisfy:
1. Positive Boundary: $\vec{w} \cdot \vec{x}_+ + b = 1$
2. Negative Boundary: $\vec{w} \cdot \vec{x}_- + b = -1$

### Step 2: Vector Projection
The margin $M$ is the distance between these two boundaries. We calculate this by taking the difference between $\vec{x_+} -\vec{x_-}$  and projecting it onto the unit normal vector of the hyperplane, $\hat{w} = \frac{\vec{w}}{\|\vec{w}\|}$.

$$M = (\vec{x}_+ - \vec{x}_-) \cdot \frac{\vec{w}}{\|\vec{w}\|}$$

### Step 3: Algebraic Substitution
Expanding the dot product:

$$M = \frac{\vec{w} \cdot \vec{x}_+ - \vec{w} \cdot \vec{x}_-}{\|\vec{w}\|}$$

Substituting the boundary equations ($\vec{w} \cdot \vec{x_+} = 1 - b$ and $\vec{w} \cdot \vec{x_-} = -1 - b$):

$$M = \frac{(1 - b) - (-1 - b)}{\|\vec{w}\|} = \frac{1 - b + 1 + b}{\|\vec{w}\|}$$

$$M = \frac{2}{\|\vec{w}\|}$$

*   **Canonical Constraints**: We scale the parameters $(\vec{w}, b)$ such that the functional margin of the support vectors is exactly 1. This creates the boundary equations $\vec{w} \cdot \vec{x_+} + b = 1$ and $\vec{w} \cdot \vec{x_-} + b = -1$. This scaling is arbitrary but mathematically convenient, as it ensures no data points fall within the margin ($y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1$) and results in the simplified margin width formula $M = \dfrac{2} {\|\vec{w}\|}$.


## 3. The Primal Optimization Problem

### Step 1:The Objective Function

* Original Goal: To maximize the margin $M = \dfrac{2} {\|\vec{w}\|}$
* Problem Transformation: In optimization, maximizing a fraction is equivalent to minimizing the denominator. To make the function easier to differentiate, we minimize the square of the norm (which is same as minimizing the norm as norm is always postive), transform the problem into a **Quadratic Optimization** problem.
*   **The Primal Objective**: 

$$ \min_{\vec{w}, b} \frac{1}{2}\|\vec{w}\|^2$$
*   **Mathematical Intuition**: The function $\frac{1}{2}\|\vec{w}\|^2$ is quadratic, meaning it forms a convex "parabolic bowl" in high-dimensional space. This structure ensures that any 
local minimum found by the optimizer is the unique **global minimum**.
*   **Calculus Trick**: Originally, we just need to minimize the norm but minimizing the square of the norm multiple by $\frac{1}{2}$ simply cancel out the exponents during differentiation to make derivatives cleaner.

### Step 2: Incorporating Constraint

We must minimize the weights while ensuring that every data point $i$ is correctly classified outside the "gutter" (the Margin)

*   **The Constraint (the rule)**: 

$$y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1 \text{  for all $i=1, \dots, n$}$$

*   **Class Label Definition ($y_i$)**: The target variable $y_i$ in the constraint is a binary label assigned as either $+1$ or $-1$. Using these specific numeric values allows the two boundary constraints to be mathematically condensed into a single inequality: $y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1$. For the positive class ($y_i = +1$), the expression remains unchanged; for the negative class ($y_i = -1$), multiplying by the negative label flips the inequality, ensuring both classes satisfy the same objective requirement.
*   **Scope of Constraints**: The condition $y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1$ must hold for all $i = 1, \dots, n$, where $n$ represents the total number of data points in the training dataset. This ensures that every training observation is correctly classified outside the margin boundaries.

## 4. Derivation of the Dual Lagrangian
The **Lagrange Multiplier Method** is a strategy for solving optimization problems subject to constraints by merging the Objective and the Constraint (rule) into a single "Super-Equation."

***Intuition: The Lagrangian Tug-of-War***

In order to maximize the margin ($M$), we must minimize the weight vector ($\vec{w}$) as much as possible. However, if we only focus on minimizing $\vec{w}$, we risk violating the fundamental SVM rule: no data points are allowed inside the margin. If a point "encroaches" on the margin, the constraint $[y_i(\vec{w} \cdot \vec{x}_i + b) - 1]$ becomes negative.

To balance these two conflicting goals, we use the Lagrangian function ($L$). We search for a Saddle Point where we minimize $L$ with respect to the Primal variables ($\vec{w}, b$) to find the simplest hyperplane, while simultaneously maximizing $L$ with respect to the Dual variables ($\alpha_i$) to ensure the constraints are strictly enforced.

For "Safe" points: Points located far away from the margin easily satisfy the constraint. For these points, the optimization finds that they are irrelevant to the boundary and sets the learned $\alpha_i$ to exactly zero.

For "Boundary" points: Points that lie exactly on the edge are our Support Vectors. For these points, the constraint is exactly zero, and the learned $\alpha_i$ is non-zero (positive). These $\alpha_i$ values represent the "pressure" these specific points exert to hold the margin in place.



### Step 1: Constructing the Lagrangian ($L$)
We define the Lagrangian by subtracting the constraints (weighted by $\alpha_i$) from our objective:

$$L(\vec{w}, b, \alpha) = \underbrace{\frac{1}{2}\|\vec{w}\|^2}_{\text{Objective (Goal)}} - \sum_{i=1}^{n} \alpha_i \underbrace{[y_i(\vec{w} \cdot \vec{x}_i + b) - 1]}_{\text{Constraint (Rules)}}$$

### Step 2: Finding Stationary Points
To minimize $L$ with respect to the primal variables $\vec{w}$ and $b$, we set their partial derivatives to zero:

1.  **$L$ partial derivative w.r.t. $\vec{w}$**: 

$$\frac{\partial L}{\partial \vec{w}} = \vec{w} - \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i = 0 \implies \vec{w} = \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i$$


2.  **$L$ partial derivative w.r.t. $b$**: 

$$\frac{\partial L}{\partial b} = -\sum_{i=1}^{n} \alpha_i y_i = 0 \implies \sum_{i=1}^{n} \alpha_i y_i = 0$$


### Step 3: Substitution into the Dual Form

Substituting the expression for $\vec{w}$ and the identity $\sum \alpha_i y_i = 0$ back into the Lagrangian we will have:

$$L(\alpha) = \sum_{i=1}^{n} \alpha_i + \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j) - \sum_{i,j} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j) - b \underbrace{\sum \alpha_i y_i}_{0}$$

*   **The Resulting Dual Form**:

As we found in Step 2 that $\sum \alpha_i y_i = 0$, the term involving the bias $b$ disappears entirely during substitution:
$$-b \sum_{i=1}^{n} \alpha_i y_i = -b(0) = 0$$
    
$$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j)$$

#### Why the index $j$ appears:

When we substitute $\vec{w} = \sum \alpha_i y_i \vec{x}_i$ back into the term $\frac{1}{2}\|\vec{w}\|^2$, we are effectively calculating the dot product of the sum with itself:

$$\|\vec{w}\|^2 = \vec{w} \cdot \vec{w} = \left( \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i \right) \cdot \left( \sum_{j=1}^{n} \alpha_j y_j \vec{x}_j \right)$$

*   **Vector Expansion**: Squaring a summation requires multiplying every term in the first sum by every term in the second sum. 
*   **Unique Counters**: If we used only index $i$, the math would imply we only multiply $i_1$ by $i_1$, $i_2$ by $i_2$, etc. By introducing index $j$, we mathematically account for the interaction (dot product) between **every possible pair** of data points in the set.

> **Tutor Insight**: The appearance of the double sum is the most critical moment in the derivation. It transforms the problem from a search for a hyperplane in coordinate space to a search for **similarities** (dot products) between points. This is what makes the **Kernel Trick** possible in the next stage of the model.

### Step 4: The Solution (Numerical Optimization)

To solve the Dual From in Step 3:

$$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j)$$

There is no single "plug-and-play" algebraic formula for the optimal $\alpha$. Because we have $n$ different $\alpha$ variables and strict constraints ( $\alpha_i \ge 0$ and $\sum \alpha_i y_i = 0$ ), we cannot solve it with simple matrix inversion.

#### 1. Quadratic Programming (QP)
The Dual problem is a **Convex Quadratic Programming** problem. In practice, it is solved using numerical algorithms such as **SMO (Sequential Minimal Optimization)**. 

The algorithm iteratively updates pairs of $\alpha_i$ and $\alpha_j$ to maximize the objective function until it reaches the global maximum. Once the computer finds the optimal $\alpha^*$, we can finally calculate our model parameters.

#### 2. The Optimal Parameters
Once $\alpha$ is solved, the geometry of our hyperplane is fully defined by the following formulas:

**Optimal Weights ($\vec{w}^*$)**: 
    
$$\vec{w}^* = \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i$$

This confirms that the hyperplane is a linear combination of only the Support Vectors (where $\alpha_i > 0$ ).

**Optimal Bias ($b^*$)**: 

Since any Support Vector $k$ must lie exactly on the margin boundary, we solve for $b$ using:

$$b^* = y_k - \vec{w}^* \cdot \vec{x}_k$$
    
In practice, this is averaged over all Support Vectors for numerical stability.

#### 3. The Final Prediction Function
To classify a new, unseen data point $\vec{x}_{new}$, the model simply checks which side of the hyperplane the point falls on:

$$f(\vec{x}_{new}) = \text{sign} \left( \sum_{i \in SV} \alpha_i y_i (\vec{x}_i \cdot \vec{x}_{new}) + b \right)$$

> **Academic Note**: Notice that the prediction only requires the **dot product** between the new point and the existing Support Vectors. This is the "gateway" to the **Kernel Trick**, where we can replace $(\vec{x}_i \cdot \vec{x}_{new})$ with a Kernel function $K(\vec{x}_i, \vec{x}_{new})$ to handle non-linear data.


AAA

## 5. Non-Linear Separation and The Kernel Trick
Linear boundaries fail for problems like **XOR**. We solve this by mapping vectors to a higher-dimensional space where they become linearly separable.

*   **Transformation $T(\vec{x})$**: A mapping from low to high dimension.
*   **The Kernel Trick**: Calculating high-dimensional dot products $T(\vec{x}_i) \cdot T(\vec{x}_j)$ is computationally expensive. Instead, we use a Kernel Function $K(\vec{x}_i, \vec{x}_j)$ that returns the same result using only the original coordinates.
*   **Classification of Unknown Vector ($\vec{u}$)**:
    $$f(\vec{u}) = \sum \alpha_i y_i K(\vec{x}_i, \vec{u}) + b$$

> **Tutor Insight**: The beauty of the Dual Formulation is that the training data only enters the calculation as a **dot product**. This is exactly what makes the "Kernel Trick" possible—we don't need to know the coordinates in the high-dimensional space, just how "similar" points are to each other.

---


## 5. The Kernel Trick & Inference
When data is not linearly separable, we map $\vec{x}$ to a higher dimension via $T(\vec{x})$.

*   **Kernel Function**: $K(\vec{x}_i, \vec{x}_j) = T(\vec{x}_i) \cdot T(\vec{x}_j)$. This allows us to compute the dot product in high-dimensional space without explicitly calculating $T(\vec{x})$.
*   **Classification of Unknown Vector ($\vec{u}$)**:
    Once the optimal $\alpha_i$ are found, we classify a new, unseen vector $\vec{u}$ using:
    $$f(\vec{u}) = \text{sign} \left( \sum_{i=1}^{n} \alpha_i y_i K(\vec{x}_i, \vec{u}) + b \right)$$

> **Tutor Insight**: In the final decision function, only points with $\alpha_i > 0$ (the Support Vectors) contribute to the sum. All other training points have no influence on the classification of $\vec{u}$.

---


## 5. The Kernel Trick (Non-Linear Cases)
Linear SVMs fail when data is not linearly separable (e.g., the XOR problem).

*   **Higher Dimensions**: We can transform data into a higher-dimensional space ($T(\vec{x})$) where a linear split is possible.
*   **The Trick**: Instead of performing expensive transformations, we use a **Kernel Function** $K(\vec{x}_i, \vec{x}_j)$ that directly calculates the dot product in that high-dimensional space:
    $$K(\vec{x}_i, \vec{x}_j) = T(\vec{x}_i) \cdot T(\vec{x}_j)$$
*   **Result**: This allows for complex, curved decision boundaries in the original space without the computational cost of extra dimensions.



> **Tutor Insight**: In your upcoming Data Science coursework, you will likely encounter the **RBF (Gaussian) Kernel**. Think of it as mapping your data to an infinite-dimensional space to find a perfect split!


