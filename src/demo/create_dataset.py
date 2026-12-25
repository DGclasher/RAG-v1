from langsmith import Client
from demo.settings import settings

client = Client(
    api_key=settings.langsmith_api_key,
)

DATASET_NAME = "talentlms-hybrid-search-eval"

if not client.has_dataset(dataset_name=DATASET_NAME):
    dataset = client.create_dataset(
        DATASET_NAME,
        description="Test queries for comparing Vector, BM25, and Hybrid (RRF) on TalentLMS API docs"
    )

    examples = [
        {
            "inputs": {"question": "certification_expire_certification"},
            "outputs": {
                "answer": "It is the timeline event mapping for Certification expired.",
                "must_contain": ["certification_expire_certification", "Certification expired"],
            },
            "metadata": {"query_type": "bm25"},
        },
        {
            "inputs": {"question": "How can I wipe out a learner's finished work and take away their diploma?"},
            "outputs": {
                "answer": "Call TalentLMS_Course::resetUserProgress with user_id, course_id, and set remove_certification to 'yes'.",
                "must_contain": ["resetUserProgress", "remove_certification"],
            },
            "metadata": {"query_type": "vector"},
        },
        {
            "inputs": {"question": "How do I filter courses using custom_field_value when the value is a date?"},
            "outputs": {
                "answer": "Call TalentLMS_Course::getByCustomField with custom_field_value. Dates must use the dash format (e.g. 11-6-2019).",
                "must_contain": ["getByCustomField", "dash format"],
            },
            "metadata": {"query_type": "hybrid"},
        },
        {
            "inputs": {"question": "Which group has the key 8t4F20p98?"},
            "outputs": {
                "answer": "Group id 2, named Test.",
                "must_contain": ["8t4F20p98", "Test"],
            },
            "metadata": {"query_type": "bm25"},
        },
        {
            "inputs": {"question": "What are the dropdown_values for custom_field_2?"},
            "outputs": {
                "answer": "1;2;3;4;5",
                "must_contain": ["1;2;3;4;5"],
            },
            "metadata": {"query_type": "bm25"},
        },
    ]

    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created dataset '{DATASET_NAME}' with {len(examples)} examples.")
else:
    print(f"Dataset '{DATASET_NAME}' already exists.")

