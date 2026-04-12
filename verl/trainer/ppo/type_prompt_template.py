TYPE_TEMPLATE_FIRST_ROLLOUT ={
    "multiple choice": (
        "First provide a caption in <info>...</info> tags. "
        "Then provide your reasoning in <thought>...</thought> tags. "
        "Finally output only the option letter (e.g., A, B, C, D) "
        "within the <answer>...</answer> tags.\n"
        "Example of the <answer> tag format:\n"
        "<answer>A</answer>"
    ),

    "numerical": (
        "First provide a caption in <info>...</info> tags. "
        "Then provide your reasoning in <thought>...</thought> tags. "
        "Finally output only the numerical value within the <answer>...</answer> tags.\n"
        "Example of the <answer> tag format:\n"
        "<answer>3.14</answer>"
    ),

    "OCR": (
        "First provide a caption in <info>...</info> tags. "
        "Then provide your reasoning in <thought>...</thought> tags. "
        "Finally output only the transcribed text within the <answer>...</answer> tags.\n"
        "Example of the <answer> tag format:\n"
        "<answer>Hello World</answer>"
    ),

    "open-ended": (
        "First provide a caption in <info>...</info> tags. "
        "Then provide your reasoning in <thought>...</thought> tags. "
        "Finally output only your answer text within the <answer>...</answer> tags.\n"
        "Example of the <answer> tag format:\n"
        "<answer>The capital of France is Paris.</answer>"
    ),

    "regression": (
        "First provide a caption in <info>...</info> tags. "
        "Then provide your reasoning in <thought>...</thought> tags. "
        "Finally output only the numerical value within the <answer>...</answer> tags.\n"
        "Example of the <answer> tag format:\n"
        "<answer>42.7</answer>"
    ),

    "math": (
        "First provide a caption in <info>...</info> tags. "
        "Then provide your reasoning in <thought>...</thought> tags. "
        "Finally output only the final result (a number or LaTeX formula) "
        "within the <answer>...</answer> tags.\n"
        "Example of the <answer> tag format:\n"
        "<answer>$$-\\dfrac{3}{2}$$</answer>"
    ),
}


TYPE_TEMPLATE_SECOND_ROLLOUT = {
    "multiple choice": (
        "Please provide only the single option letter (e.g., A, B, C, D, etc.)\n"
        "Example:\nA"
    ),
    "numerical": (
        "Please provide only the numerical value.\n"
        "Example:\n3.14"
    ),
    "OCR": (
        "Please provide only the transcribed text.\n"
        "Example:\nHello World"
    ),
    "open-ended": (
        "Please provide only your text answer.\n"
        "Example:\nThe capital of France is Paris."
    ),
    "regression": (
        "Please provide only the numerical value.\n"
        "Example:\n42.7"
    ),
    "math": (
        "Please provide only the final result (a number or a LaTeX formula).\n"
        "Example:\n$$-\\dfrac{3}{2}$$"
    ),
}