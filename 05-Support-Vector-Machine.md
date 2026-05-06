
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

AAA

## 4. Derivation of the Dual Lagrangian
The **Lagrange Multiplier Method** is a strategy for solving optimization problems subject to constraints by merging the Objective and the Constraint (rule) into a single "Super-Equation."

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


***Note***:
When we substitute $\vec{w} = \sum \alpha_i y_i \vec{x}_i$ back into the term $\frac{1}{2}\|\vec{w}\|^2$, we are effectively calculating the dot product of the sum with itself:

$$\|\vec{w}\|^2 = \vec{w} \cdot \vec{w} = \left( \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i \right) \cdot \left( \sum_{j=1}^{n} \alpha_j y_j \vec{x}_j \right)$$

#### Why the index $j$ appears:
*   **Vector Expansion**: Squaring a summation requires multiplying every term in the first sum by every term in the second sum. 
*   **Unique Counters**: If we used only index $i$, the math would imply we only multiply $i_1$ by $i_1$, $i_2$ by $i_2$, etc. By introducing index $j$, we mathematically account for the interaction (dot product) between **every possible pair** of data points in the set.
*   **The Resulting Dual Form**:
    $$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j)$$

### Step 4: The Vanishing Bias
Because we found in Step 2 that $\sum \alpha_i y_i = 0$, the term involving the bias $b$ disappears entirely during substitution:
$$-b \sum_{i=1}^{n} \alpha_i y_i = -b(0) = 0$$

> **Tutor Insight**: The appearance of the double sum is the most critical moment in the derivation. It transforms the problem from a search for a hyperplane in coordinate space to a search for **similarities** (dot products) between points. This is what makes the **Kernel Trick** possible in the next stage of the model.

BBB

## 4. Derivation of the Dual Lagrangian
The **Lagrange Multiplier Method** is a strategy for solving optimization problems subject to constraints by merging the objective and the rules into a single "Super-Equation."

### Step 1: Constructing the Lagrangian ($L$)
We define the Lagrangian by subtracting the constraints (weighted by $\alpha_i$) from our objective:

$$L(\vec{w}, b, \alpha) = \underbrace{\frac{1}{2}\|\vec{w}\|^2}_{\text{Objective (Goal)}} - \sum_{i=1}^{n} \alpha_i \underbrace{[y_i(\vec{w} \cdot \vec{x}_i + b) - 1]}_{\text{Constraint (Rules)}}$$

### Step 2: Finding Stationary Points
To minimize $L$ with respect to the primal variables $\vec{w}$ and $b$, we set their partial derivatives to zero:

1.  **Partial w.r.t. $\vec{w}$**: $\frac{\partial L}{\partial \vec{w}} = 0 \implies \vec{w} = \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i$
2.  **Partial w.r.t. $b$**: $\frac{\partial L}{\partial b} = 0 \implies \sum_{i=1}^{n} \alpha_i y_i = 0$

### Step 3: Substitution and the Double Summation
When we substitute $\vec{w} = \sum \alpha_i y_i \vec{x}_i$ back into the term $\frac{1}{2}\|\vec{w}\|^2$, we are effectively calculating the dot product of the sum with itself:

$$\|\vec{w}\|^2 = \vec{w} \cdot \vec{w} = \left( \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i \right) \cdot \left( \sum_{j=1}^{n} \alpha_j y_j \vec{x}_j \right)$$

#### Why the index $j$ appears:
*   **Vector Expansion**: Squaring a summation requires multiplying every term in the first sum by every term in the second sum. 
*   **Unique Counters**: If we used only index $i$, the math would imply we only multiply $i_1$ by $i_1$, $i_2$ by $i_2$, etc. By introducing index $j$, we mathematically account for the interaction (dot product) between **every possible pair** of data points in the set.
*   **The Resulting Dual Form**:
    $$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i=1}^{n} \sum_{j=1}^{n} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j)$$

### Step 4: The Vanishing Bias
Because we found in Step 2 that $\sum \alpha_i y_i = 0$, the term involving the bias $b$ disappears entirely during substitution:
$$-b \sum_{i=1}^{n} \alpha_i y_i = -b(0) = 0$$

> **Tutor Insight**: The appearance of the double sum is the most critical moment in the derivation. It transforms the problem from a search for a hyperplane in coordinate space to a search for **similarities** (dot products) between points. This is what makes the **Kernel Trick** possible in the next stage of the model.



## 4. Derivation of the Dual Lagrangian
The **Lagrange Multiplier Method** is a strategy for finding the local maxima and minima of a function subject to equality or inequality constraints. It allows us to merge our objective and our rules into a single "Super-Equation."

### Step 1: The Lagrangian Function ($L$)
We define the Lagrangian by subtracting the constraints (weighted by $\alpha_i$) from our objective:

$$L(\vec{w}, b, \alpha) = \underbrace{\frac{1}{2}\|\vec{w}\|^2}_{\text{Objective (Goal)}} - \sum_{i=1}^{n} \alpha_i \underbrace{[y_i(\vec{w} \cdot \vec{x}_i + b) - 1]}_{\text{Constraint (Rules)}}$$

*   **Lagrange Multipliers ($\alpha_i$)**: Unlike hyperparameters (which are set before training), **$\alpha_i$ is a learned parameter**. It represents the "weight" or "pressure" each data point exerts on the decision boundary.
    *   **$\alpha_i = 0$**: The point is "safe" and correctly classified outside the margin. It has no influence on the final hyperplane.
    *   **$\alpha_i > 0$**: The point is a **Support Vector**. These points lie exactly on the "fence" (the margin boundary) and are the only observations used to calculate the final weights $\vec{w}$.
*   **Complementary Slackness**: This condition dictates that the product of the multiplier and the constraint must be zero ($\alpha_i [g(x_i)] = 0$). This is why only points on the boundary (where the constraint equals zero) can have a non-zero $\alpha_i$.


### Step 2: Finding Stationary Points
To minimize $L$ with respect to the primal variables $\vec{w}$ and $b$, we take partial derivatives and set them to zero:

1.  **With respect to $\vec{w}$**: 

$$\frac{\partial L}{\partial \vec{w}} = \vec{w} - \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i = 0 \implies \vec{w} = \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i$$

*(Insight: The optimal weights are simply a linear combination of the support vectors.)*

2.  **With respect to $b$**:
    
$$\frac{\partial L}{\partial b} = -\sum_{i=1}^{n} \alpha_i y_i = 0 \implies \sum_{i=1}^{n} \alpha_i y_i = 0$$
    
*(Insight: The sum of the weighted labels must be zero for the solution to be stable.)*

### Step 3: Substitution and the "Vanishing" Bias
Substituting the expression for $\vec{w}$ and the identity $\sum \alpha_i y_i = 0$ back into the Lagrangian:

$$L(\alpha) = \sum_{i=1}^{n} \alpha_i + \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j) - \sum_{i,j} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j) - b \underbrace{\sum \alpha_i y_i}_{0}$$

Since the $b$ term is multiplied by zero, it vanishes. Combining the quadratic terms ($\frac{1}{2} - 1 = -\frac{1}{2}$), we arrive at the **Dual Problem**:

$$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j)$$

> **Tutor Insight**: The Dual form is often preferred because the data $\vec{x}$ only appears as a **dot product**. This is the mathematical "gateway" that allows the use of Kernels to handle non-linear data.


## 3. The Primal Optimization Problem
To maximize the margin $M$, we must minimize the denominator $\|\vec{w}\|$. For computational efficiency in differentiation, we formulate the **Primal Problem**:

*   **Objective**: $\min_{\vec{w}, b} \frac{1}{2}\|\vec{w}\|^2$
*   **Subject to**: $y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1$ for all $i=1, \dots, n$.

*   **Class Label Definition ($y_i$)**: The target variable $y_i$ is a binary label assigned as either $+1$ or $-1$. Using these specific numeric values allows the two boundary constraints to be mathematically condensed into a single inequality: $y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1$. For the positive class ($y_i = +1$), the expression remains unchanged; for the negative class ($y_i = -1$), multiplying by the negative label flips the inequality, ensuring both classes satisfy the same objective requirement.
*   **Scope of Constraints**: The condition $y_i(\vec{w} \cdot \vec{x}_i + b) \ge 1$ must hold for all $i = 1, \dots, n$, where $n$ represents the total number of data points in the training dataset. This ensures that every training observation is correctly classified outside the margin boundaries.

## 4. Derivation of the Dual Lagrangian
We solve the constrained problem using **Lagrange Multipliers** ($\alpha_i$).

### Step 1: The Lagrangian Function ($L$)
$$L = \frac{1}{2}\|\vec{w}\|^2 - \sum_{i=1}^{n} \alpha_i [y_i(\vec{w} \cdot \vec{x}_i + b) - 1]$$

### Step 2: Finding Stationary Points
We take partial derivatives with respect to the primal variables $\vec{w}$ and $b$ and set them to zero:
1.  $\frac{\partial L}{\partial \vec{w}} = \vec{w} - \sum \alpha_i y_i \vec{x}_i = 0 \implies \vec{w} = \sum_{i=1}^{n} \alpha_i y_i \vec{x}_i$
2.  $\frac{\partial L}{\partial b} = -\sum \alpha_i y_i = 0 \implies \sum_{i=1}^{n} \alpha_i y_i = 0$

### Step 3: Substitution into the Dual Form
Substituting $\vec{w}$ and the fact that the $b$ term vanishes (since $\sum \alpha_i y_i = 0$), we arrive at the **Dual Problem**:
$$\max_{\alpha} \sum_{i=1}^{n} \alpha_i - \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j (\vec{x}_i \cdot \vec{x}_j)$$

> **Tutor Insight**: Notice that the training data $\vec{x}_i$ now only appears as a **dot product**. This is the mathematical "opening" that allows us to apply the Kernel Trick.

## 5. The Kernel Trick & Inference
When data is not linearly separable, we map $\vec{x}$ to a higher dimension via $T(\vec{x})$.

*   **Kernel Function**: $K(\vec{x}_i, \vec{x}_j) = T(\vec{x}_i) \cdot T(\vec{x}_j)$. This allows us to compute the dot product in high-dimensional space without explicitly calculating $T(\vec{x})$.
*   **Classification of Unknown Vector ($\vec{u}$)**:
    Once the optimal $\alpha_i$ are found, we classify a new, unseen vector $\vec{u}$ using:
    $$f(\vec{u}) = \text{sign} \left( \sum_{i=1}^{n} \alpha_i y_i K(\vec{x}_i, \vec{u}) + b \right)$$

> **Tutor Insight**: In the final decision function, only points with $\alpha_i > 0$ (the Support Vectors) contribute to the sum. All other training points have no influence on the classification of $\vec{u}$.

---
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

*   **Objective Function**: $\min \frac{1}{2}\|\vec{w}\|^2$, as it is equivalent to Maximizing $M=dfrac{2}{|\vec{w}|}$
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


