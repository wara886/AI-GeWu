from scripts.eval_user_experience_rag import contains_any_group, result_text


def test_retrieve_only_evaluation_reads_generation_context():
    payload = {
        "answer": "",
        "context": "Consumer group members receive a PARTITION assignment for coordinated consumption.",
        "results": [{"content": "consumer group PARTITI"}],
    }

    evidence = result_text(payload)

    assert contains_any_group(
        evidence,
        [["consumer", "消费者"], ["group", "组"], ["partition", "分区", "负载", "消费"]],
    )
