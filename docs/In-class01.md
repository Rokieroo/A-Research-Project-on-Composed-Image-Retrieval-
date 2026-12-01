# Personal Assignment 6

## Student & Course Information

| Field | Details |
| :--- | :--- |
| **Course** | SC203 |
| **Assignment** | In-Class 01 |
| **Student Name** | Lê Hồng Đăng |
| **Student ID** | 25125040 |
| **Class / Section** | 25A02 |
| **Date** | 2026-11-21 |

---

## Questions & Answers

### Question 1

**Question:**
> If a researcher decides to use the .10 level rather than the .05 level of significance, what type of error is more likely to be made? Why?

**Answer:**
The Type I error is more likely to be made, because as $\alpha$ increases from $.05$ to $.10$, the probability of falsely rejecting a true null hypothesis increases.

---

### Question 2

**Question:**
> If the .01 level is used, what type of error is more likely? Why?

**Answer:**
The Type II error is more likely to be made, because lowering $\alpha$ to $.01$ makes rejecting $H_0$ much stricter, increasing $\beta$.

---

### Question 3

**Question:**
> A researcher collects data on children’s weights from a random sample of children in the South and concludes that children living there weigh less than the national average. The researcher, however, does not realize that the sample includes many children who are small for their age and that in reality there is no difference in weight between children in the South and the national average.
> What type of error is the researcher making?

**Answer:**
The researcher is making type I error, because there is no difference in weight, but the researcher concludes that the weight in the Southern is less than the national average.

---

### Question 4

**Question:**
> Give 03 examples:
>
> - 01 for two-tailed test
> - 01 for one-tailed test (left)
> - 01 for one-tailed test (right)

**Answer:**

1. **Two-tailed test ($H_1: \mu \neq \mu_0$):**
   A bottling machine is set to fill each water bottle with 500 ml. The quality team wants to check whether the actual average volume is different from 500 ml (either less or more).
   - $H_0: \mu = 500\text{ ml}$
   - $H_1: \mu \neq 500\text{ ml}$

2. **One-tailed test – Left-tailed ($H_1: \mu < \mu_0$):**
   The current average response time of a database API is 120 ms. Engineers add a new caching layer and want to test whether the average response time has dropped below 120 ms.
   - $H_0: \mu \geq 120\text{ ms}$
   - $H_1: \mu < 120\text{ ms}$

3. **One-tailed test – Right-tailed ($H_1: \mu > \mu_0$):**
   A traditional rice variety yields an average of 6.5 tons/hectare. Researchers develop a new rice strain and want to test whether its average yield is higher than 6.5 tons/hectare.
   - $H_0: \mu \leq 6.5\text{ tons/hectare}$
   - $H_1: \mu > 6.5\text{ tons/hectare}$

---

### Question 5

**Question:**
> Give an example that missing a FP is more serious than missing a FN.
> Give an example for the opposite case to the above.

**Answer:**

1. **FP is more serious than FN:**
   In a criminal trial, let $H_0$ be that the defendant is innocent and $H_1$ be that the defendant is guilty. A False Positive means convicting an innocent person, while a False Negative means letting a guilty person go free due to lack of evidence. Here, FP is much more serious because punishing an innocent person ruins their life, so courts keep $\alpha$ very low.

2. **Opposite case – FN is more serious than FP:**
   In a building fire or gas leak alarm system, let $H_0$ be that the building is safe and $H_1$ be that there is a fire or gas leak. A False Positive is a false alarm that only causes a brief evacuation, while a False Negative means the alarm fails to go off during a real fire or leak. Here, FN is much more serious because missing a real hazard can cause severe damage or loss of life.
