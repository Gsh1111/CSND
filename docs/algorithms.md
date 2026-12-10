# CSND method guide

The reference follows the paper's Profile, Group, Differentiate, and
Coordinate stages. The examples use $M=8$ CAGN branches,
$B=4$ CATN ranges, $T=8$ time steps, and BitWeave order $q=2$.

## Profile

An input histogram $H_u$ describes the afferent distribution of one
primitive instance $u$. Construct histograms in the same coordinate system
for instances of the same primitive. Shared sensitivity region IDs refer to
the same coordinate intervals across those instances.

`matched_sse` works at a captured primitive-output boundary. The caller
supplies the continuation to final logits and an ordered, even set of
distinct output coordinates within a region. Alternating signs make the
support balanced. The routine keeps that support and direction fixed across
the target SSEs and evaluates both perturbation signs. Let $E_k$ be the
realized primitive-output SSE and $\Delta_k$ the mean of the two KL
divergences from the clean output distribution to the perturbed distributions.
The slope for region $r$ of instance $u$ is

$$
S_{u,r}=\frac{\sum_k E_k\,\Delta_k}{\sum_k E_k^2}.
$$

The reference records the mean realized SSE of the two perturbed outputs.

## Group

`compare_contexts` rebins the histograms on common edges and smooths them
to obtain $p_u,p_v$. With $R=R_u\cap R_v$ the nonempty intersection of
measured regions and $\ell_{u,r}=\log(S_{u,r}+\epsilon)$, the distances are

$$
\begin{aligned}
d_{\mathrm{in}} &= \tfrac12
  \bigl[D_{\mathrm{KL}}(p_u\Vert p_v)+D_{\mathrm{KL}}(p_v\Vert p_u)\bigr],\\
d_{\mathrm{sens}} &=
  \sqrt{\tfrac1{|R|}\sum_{r\in R}(\ell_{u,r}-\ell_{v,r})^2}.
\end{aligned}
$$

A compatible pair shares a primitive type, has
$|R|/|R_u\cup R_v|\geq 0.5$, and satisfies both thresholds
$\tau_{\mathrm{in}}=\tau_{\mathrm{sens}}=2$ by default.
`group_contexts` uses complete-link clustering, so every cross-group pair
must be compatible before a merge. The larger threshold-normalized distance
ranks compatible merges. Setting both thresholds to zero in this entry point
selects per-instance fitting. Instances in a functional population share its
CAGN intervals and BitWeave parameters.

CATN representation populations use a separate complete-link grouping.
Supply the encoder role, module type, and encoding convention for each context
together with its histogram. `group_encoder_contexts` uses symmetric KL
with threshold $\tau_{\mathrm{enc}}=0.1$ by default.

## Differentiate

### Context-Aware Threshold Neuron (CATN)

`fit_catn_boundaries` chooses candidate ranges by dynamic programming over
count-weighted reconstruction SSE at histogram bin centers. Clip $|x|$
to the represented magnitude range, obtaining $x_c$. Select range $k$ with
$x_c\in[b_k,b_{k+1})$, including the final endpoint in the last range.
With $\delta_k=b_{k+1}-b_k$ and $r_0=x_c-b_k$, reconstruction is

$$
\begin{aligned}
c_t &= \mathbb I[r_{t-1}>\delta_k 2^{-t}]\,\delta_k 2^{-t},\\
r_t &= r_{t-1}-c_t,\\
\widehat x &= \operatorname{sign}(x)\left(b_k+\sum_{t=1}^T c_t\right).
\end{aligned}
$$

The signed role restores the sign, and the probability role preserves exact
zero. For nonzero probability inputs the magnitude is reconstructed directly.

### Context-Aware Gated Neuron (CAGN)

`allocate_intervals` consumes a pooled afferent histogram and regional
sensitivity slopes. The histogram bounds the trainable domain.
`pool_sensitivity` computes $S_{g,r}$ by averaging measured slopes with
regional input counts as weights. For bin $I=I_{g,j}$, the three signals
and their weighted importance are

$$
\begin{aligned}
F_{g,j} &= n_{g,j}/\textstyle\sum_k n_{g,k},\\
C_{g,j} &= \min_{\alpha,\gamma}\frac{1}{|I|}
  \int_I \bigl(f_{p(g)}(x)-\alpha x-\gamma\bigr)^2\,dx,\\
S_{g,j} &= \sum_r \frac{|I\cap R_{g,r}|}{|I|}\,S_{g,r},\\
\bar X_{g,j} &= \lim_{\epsilon\downarrow 0}
    \frac{X_{g,j}}{\max_k X_{g,k}+\epsilon},\qquad X\in\{F,C,S\},\\
W_{g,j} &= \lambda_F\bar F_{g,j}+\lambda_C\bar C_{g,j}+\lambda_S\bar S_{g,j}.
\end{aligned}
$$

The reference estimates the local best-affine complexity $C_{g,j}$ on a
uniform grid. Each all-zero signal contributes zero, and the default
weights $(\lambda_F,\lambda_C,\lambda_S)$ are $(0.5,0.25,0.25)$. The cuts
divide the cumulative importance approximately evenly. If all importance is
zero, the reference uses uniform intervals over the supplied domain.
After any caller-provided input transform, CAGN clamps its input and its
hard gate activates one interval.

### BitWeave

For the selected interval $A_{g,m}=[a,b]$, write $\Delta=b-a$ and let
$x_g$ be the transformed and clamped input. Starting at $v_0=x_g$ and
$z_0=0$, the branch updates and initial parameters are

$$
\begin{aligned}
v_t &= v_{t-1}-h_t z_{t-1}, & z_t &= \mathbb I[v_t>\theta_t],\\
\theta_t^{(0)} &= a+\Delta 2^{-t}, &
h_1^{(0)} &= 0,\qquad h_t^{(0)}=\Delta 2^{1-t}\quad(t\ge 2).
\end{aligned}
$$

`temporal_features` returns the spike co-occurrences through order $q$,
including the constant feature. The decoder is

$$
D_q(x_g;\Theta)=
\sum_{\substack{\mathcal J\subseteq[T]\\|\mathcal J|\le q}}
\beta_{\mathcal J}\prod_{t\in\mathcal J} z_t.
$$

For $T=8$ and $q=2$ there are 37 coefficients. Decoder initialization
evaluates the analytic primitive on a uniform grid and solves
$(\Phi^\top\Phi+\lambda I)\beta^{(0)}=\Phi^\top y$ with $\lambda=10^{-8}$.
`fit_independent` trains thresholds, resets, and decoder coefficients
against the conditional squared error on each interval

$$
\mathbb E_{x\sim P_g(\cdot\mid A_{g,m})}
\left[(D_q(x;\Theta_{g,m})-f_{p(g)}(x))^2\right].
$$

The reference sums the occupied intervals' empirical means in one SGD
update, which gives each parameter slice the same gradient as fitting its
branch independently. Each reference update uses the supplied calibration
batch. The forward spike is hard. With
$s_t=(v_t-\theta_t)/(|v_t|+1)$, the spike's backward derivative with
respect to $s_t$ is $[1-|s_t|]_+$.

## Coordinate

Circuit-aware joint refinement starts from the independently fitted
populations. The context-balanced normalized module loss is

$$
\mathcal L_{\mathrm{circuit}}
=\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}
\frac{\operatorname{MSE}(\widehat{\mathcal M}_c(X;\Theta),\mathcal M_c(X))}
     {\mathbb E[\mathcal M_c(X)^2]+\epsilon}.
$$

`forward_preserving_proxy` implements
$\widehat f_g(\operatorname{sg}(x))+\rho_{p(g)}(x)-
\operatorname{sg}(\rho_{p(g)}(x))$, where $\operatorname{sg}$ is
stop-gradient. The first term preserves the converted forward value.
Input gradients follow the finite analytic proxy, and gradients to branch
parameters follow the approximation. The example clamps the Exp proxy above
at 10 and the Inverse proxy below at $10^{-6}$.

`joint_refine` updates the selected thresholds, resets and decoder
coefficients. Only selected BitWeave blocks use training mode during
fitting, with the other modules in evaluation mode. The caller supplies
separate fitting and held-out context batches. The selection pass uses the
deployment forward path and retains a refined checkpoint only if held-out
normalized module loss improves. The example reports test NMSE on a third,
separate synthetic sample set.

The Softmax example composes fitted Exp and Inverse populations with a fixed
CATN probability encoder. Ordinary PyTorch max, sum, and multiplication make
the circuit boundaries explicit. The two converted primitives use the
learned spike decoders at inference.
