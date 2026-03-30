from cook_agent.prompts import NODE1_SYSTEM_PROMPT, build_node3_prompt


def test_node1_prompt_preserves_red_lines_expansion_and_detail():
    assert "Expand the request into 4-8 search_queries" in NODE1_SYSTEM_PROMPT
    assert "Guess likely dish names when the user's request is vague or ingredient-driven." in (
        NODE1_SYSTEM_PROMPT
    )
    assert "Expand ingredient combinations into natural dish and recipe queries." in NODE1_SYSTEM_PROMPT
    assert "Preserve long-form" in NODE1_SYSTEM_PROMPT
    assert "red lines" in NODE1_SYSTEM_PROMPT
    assert "output discipline" in NODE1_SYSTEM_PROMPT
    assert "Never drop allergies, dislikes, or other safety constraints." in NODE1_SYSTEM_PROMPT
    assert "Never flatten the prompt into generic keywords when the user gave nuanced instructions." in (
        NODE1_SYSTEM_PROMPT
    )
    assert "Do not aggressively shorten the user-provided system prompts or instructions." in (
        NODE1_SYSTEM_PROMPT
    )
    assert "Favor completeness over brevity when the two are in tension." in NODE1_SYSTEM_PROMPT
    assert "Return structured planning data only." in NODE1_SYSTEM_PROMPT
    assert "scene补足" in NODE1_SYSTEM_PROMPT


def test_node3_prompt_requires_markdown_first_and_tail_only_structured_output():
    prompt = build_node3_prompt(
        user_input="三个人，土豆，番茄，想吃清淡一点",
        servings=3,
        global_requests="两菜一汤",
        reference_cards=["番茄炒蛋", "土豆炖牛腩"],
        inventory_audit="土豆够用，番茄需要补足",
    )

    assert "Produce streaming Markdown as the main user-facing output." in prompt
    assert "Treat structured output as an optional final tail payload, not the primary surface." in (
        prompt
    )
    assert "If you emit a final structured payload, do it only after the Markdown stream is complete." in (
        prompt
    )
    assert "Stream the answer in Markdown." in prompt
    assert "Keep the streamed Markdown as the primary output channel." in prompt
    assert "Inventory audit:" in prompt
    assert "Inspiration filtering:" in prompt
    assert "Macro alignment:" in prompt
    assert "Self-Audit" in prompt
    assert "Zero Over-Allocation" in prompt
    assert "optional final tail payload" in prompt
    assert "main user-facing output" in prompt
    assert "三个人，土豆，番茄，想吃清淡一点" in prompt
    assert "土豆够用，番茄需要补足" in prompt
