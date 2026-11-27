"""
Decision policies for strategic agents (passed to Population.step_all_papers as `drl_integrator`).

Every policy implements select_action(agent, paper, population, decision_type, **kw) -> {0, 1}:
    raise: 1 = issue the ultimatum proposed by the greedy rule, 0 = do not
    agree: 1 = accept,                                     0 = reject
    pull : 1 = withdraw after rejection,                   0 = insist (destroys the paper)

Heuristic benchmarks (R1#4, R2#10):
    GreedyPolicy          - the greedy rule of the original model (sanity check: same as greedy agents)
    AlwaysWithdrawPolicy  - greedy raise / agree, never insist
    NeverRaisePolicy      - never issue an ultimatum, greedy agree, (pull never reached)
DRLPolicy (learned) is in drl_v2.py.
"""


class GreedyPolicy:
    name = "greedy"

    def _greedy(self, agent, paper, decision_type, kw):
        author_list = kw.get("author_list", paper.get_author_list())
        if decision_type == "raise":
            return 1                       # the greedy rule already proposed this ultimatum
        if decision_type == "agree":
            return int(agent.would_accept_chicken_for_paper(
                paper.paper_id, author_list, kw["proposed_author_list"], paper=paper))
        if decision_type == "pull":
            return int(agent.decide_withdraw_chicken_for_paper(paper.paper_id, author_list, paper=paper))
        raise ValueError(decision_type)

    def select_action(self, agent, paper, population, decision_type, **kw):
        return self._greedy(agent, paper, decision_type, kw)


class AlwaysWithdrawPolicy(GreedyPolicy):
    name = "always_withdraw"

    def select_action(self, agent, paper, population, decision_type, **kw):
        if decision_type == "pull":
            return 1
        return self._greedy(agent, paper, decision_type, kw)


class NeverRaisePolicy(GreedyPolicy):
    name = "never_raise"

    def select_action(self, agent, paper, population, decision_type, **kw):
        if decision_type == "raise":
            return 0
        return self._greedy(agent, paper, decision_type, kw)


HEURISTICS = {p.name: p for p in (GreedyPolicy, AlwaysWithdrawPolicy, NeverRaisePolicy)}
