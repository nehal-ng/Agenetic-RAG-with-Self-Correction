from graders.hallucination_grader import grade_hallucination


def test_hallucination_grader_grounded():
    result = grade_hallucination(
        "What guides bail?",
        ["Courts consider seriousness of accusation, flight risk, and tampering with evidence."],
        "Courts consider seriousness of accusation, flight risk, and tampering with evidence."
    )
    assert result.passed


def test_hallucination_grader_hallucinated():
    result = grade_hallucination(
        "What guides bail?",
        ["Courts consider seriousness of accusation."],
        "Courts always grant bail after seven days and impose mandatory fines."
    )
    assert not result.passed

