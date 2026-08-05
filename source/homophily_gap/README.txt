Membership-conditioned homophily-gap experiments

This folder implements the synthetic study behind the theorem roadmap:

    psi_gap -> margin_gap -> loss_gap -> membership-inference advantage

The synthetic runner uses a binary contextual SBM, a linearized one-layer GCN
(mean aggregation followed by logistic regression), and a loss-threshold MIA.

Run the full synthetic sweep:

    python source\homophily_gap\run_synthetic_experiments.py

Plot the theorem-chain diagnostics:

    python source\homophily_gap\plot_synthetic_results.py --results results\homophily_gap\<run-id>\results.csv

Measure real-graph membership-conditioned homophily gaps:

    python source\homophily_gap\analyze_real_homophily_gap.py

After rerunning the Cora/Chameleon target experiments with the updated result
schema, the real-data analyzer can merge geometry with leakage metrics:

    python source\homophily_gap\analyze_real_homophily_gap.py ^
      --cora_results results\cora\<run-id>\results.csv ^
      --chameleon_results results\chameleon\<run-id>\results.csv

Key synthetic columns:

    rho_gap      = member_rho - nonmember_rho
    psi_gap      = sqrt(d_member) * |rho_member| - sqrt(d_nonmember) * |rho_nonmember|
    margin_gap   = mean signed margin(member) - mean signed margin(nonmember)
    loss_gap     = mean loss(nonmember) - mean loss(member)
    attack_adv   = loss-threshold membership advantage

The "theory_proxy_*" fields are deterministic proxies from the clean theorem
chain, not theorem-certified lower bounds for finite sampled graphs.

