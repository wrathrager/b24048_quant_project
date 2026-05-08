# Project: Financial Risk Modeling (VaR vs CVaR)

## Objective
Compare VaR, CVaR, and Semivariance across multiple models and datasets.

## Structure
- Models:
  - Historical Simulation (HS)
  - GARCH
  - Student-t simulation (heavy tails)
  - GAN (for synthetic data)

- Datasets:
  - NIFTY 50 (^NSEI)
  - Bitcoin (BTC-USD)
  - Yield Curve (US Treasury)

## Key Goals
1. Show VaR limitations
2. Demonstrate CVaR superiority
3. Analyze heavy-tailed distributions (Student-t)
4. Evaluate GAN for tail risk improvement

## Risk Metrics
- VaR (quantile)
- CVaR (expected shortfall)
- Semivariance (downside risk)

## Experiments
- Compare VaR vs CVaR under:
  - Normal distribution
  - Student-t distribution
- Backtesting (VaR violations)
- Model comparison (HS vs GARCH vs GAN)

## Current Progress
- Folder structure created
- Data collection starting

## Next Tasks
1. Load datasets
2. Compute log returns
3. Implement risk metrics
4. Build HS + GARCH models
5. Run experiments

## Constraints
- Deadline: May 5
- Prefer simple GAN (not complex architectures)



## previous chat with chatgpt
so i got a project from my tutor who teaches me intro to quant finance subject and he gave me this resewarch paper to read and learn and take reference from what should i do in my project i have amde a iteration throiugh it project me the learnings of it an dfwhat are the useful things, also if any other good suggestions to read about, also for risk mesure he has always focused to use cvar and semi variance in place of var , what alll thinmgs can i do and experiment to impress him and maybe publish my work
i have to complete this project an dpresent on 7th may so i need to finish everything before 5th may atleast how to rpoceed, and what all we do on what dtatset design a plan
we will move with this
Your project should have:

Intro (VaR problem)
Theory (CVaR + semivariance)
Models (HS, GARCH)
Experiments
Results
Conclusion (CVaR wins)   

and we will include:Option A (best)

👉 CVaR vs VaR under heavy-tailed distributions

Use Student-t simulation
Option B

👉 GAN improves CVaR estimation

Compare HS vs GAN tail  
these two also
also give me the root folder construction so that i start my work right now and how to proceed with the dtata collection for all the tehree types: equity(nifty50), btc, yield curve