from graders.relevance_grader import grade_relevance


def test_relevance_grader_relevant():
    result = grade_relevance("bail in non-bailable offences", "Courts consider the seriousness of accusation while granting bail in non-bailable offences.")
    assert result.score >= 0.7
    assert result.passed


def test_relevance_grader_irrelevant():
    result = grade_relevance("bail in non-bailable offences", "Contracts should be read as a whole.")
    assert result.score < 0.7
    assert not result.passed

