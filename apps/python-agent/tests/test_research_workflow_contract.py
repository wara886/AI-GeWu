from scripts.research_workflow_smoke import _has_cmax_formula


def test_cmax_formula_accepts_plain_text_and_latex_notation():
    assert _has_cmax_formula("Cmax = 1 / sin(theta_a)^2，其中 theta_a 是接收半角。")
    assert _has_cmax_formula(r"$$C_{\max}=\frac{1}{\sin^2\theta_a}$$")
    assert not _has_cmax_formula("CPC 的聚光比会随接收角变化。")
