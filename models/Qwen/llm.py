import json
import re
import time
from pathlib import Path

from llama_cpp import Llama


# ==============================
# Model Configuration
# ==============================

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "Qwen3-0.6B-Q4_0.gguf"

N_CTX = 2048
N_THREADS = 4
MAX_TOKENS = 384


# ==============================
# Supported Task Types
# ==============================

TASK_TYPES = [
    "existence",
    "counting",
    "listing",
    "attribute",
    "ocr",
    "complex"
]


# ==============================
# Semantic Classification Prompt
# ==============================

TASK_SYSTEM_PROMPT = """
You classify a user's visual question. You cannot see the image.
Do not answer it, guess image contents, or invent detections.
Return only JSON: {"tasks":[{"task_type":"...","target":"...","attribute":null}]}.
The six task_type values are existence, counting, listing, attribute, ocr, complex.

Choose the category by the ANSWER REQUESTED, not isolated words:
- existence: whether an object or text is present. The answer is yes/no about
  PRESENCE ONLY, not an activity, property, or relationship.
- counting: a NUMBER of instances, words, letters, or categories. Comparing
  possible quantities is counting too. Counting written words is not reading them.
- listing: NAMES or TYPES of objects present. Naming, enumerating, identifying
  object categories, inventories, and "what is in the picture" are listing.
  This is not existence and not a visual attribute. A restricted group such as
  tools or flowers is still listing; keep that group as the target.
- attribute: a STATIC visible property: color, shape, material, texture, pattern,
  appearance, or clothing. What an object LOOKS LIKE, not what it is DOING.
- ocr: the actual WRITTEN CONTENT: read, copy, transcribe, extract words or lettering.
  Listing written words is ocr. Merely checking for writing is existence;
  asking its quantity is counting. An instruction NOT to read does not request ocr.
- complex: ACTIONS, activities, interactions, LOCATION/SPATIAL relationships,
  distance comparisons, weather/scene conditions, reasons, predictions, or context.
  "Is X doing Y?" and "Is X under Y?" are complex despite their yes/no form.
  Action, weather, and location are NEVER attribute. Otherwise use complex.

TARGET:
Use the named object, not "image", when a specific subject is given.
Use singular canonical names: people/pedestrians/children -> person;
automobiles -> car; sofas -> couch; traffic lights -> traffic light;
bikes -> bicycle; fridges -> refrigerator; televisions -> tv.
Keep multiword object names. For a named object's part, cover, or label, keep
the parent object: a car's door -> car. Never invent a subject or property.
Global object inventories and global text reading use target "image".
Keep unsupported subjects (helmet, tools, flowers, etc.) as their own target;
being unsupported does not change the semantic category.

ATTRIBUTE:
Use null for existence/counting/listing; "text" for ocr; the requested property
for attribute; action/spatial_relationship/weather/reasoning/etc. for complex.
Use JSON null, not the string "null". Each task has exactly these three fields.
Return ONE task for ONE requested answer, even when several objects are mentioned.
Do not split a relationship into tasks for its participants or invent candidate objects.
Split only explicitly independent requests, such as counting AND reading. Reading text IF an
object exists is ONE ocr task; the presence condition is only a prerequisite.
Ignore explicitly excluded requests such as "without counting" or "do not read".

Examples (question -> complete JSON):
Is an elephant present?
{"tasks":[{"task_type":"existence","target":"elephant","attribute":null}]}
Is any text visible?
{"tasks":[{"task_type":"existence","target":"text","attribute":null}]}
Are there four trucks or five?
{"tasks":[{"task_type":"counting","target":"truck","attribute":null}]}
How many letters are on the label?
{"tasks":[{"task_type":"counting","target":"letter","attribute":null}]}
Give the names of all objects in view.
{"tasks":[{"task_type":"listing","target":"image","attribute":null}]}
What things are in the photograph?
{"tasks":[{"task_type":"listing","target":"image","attribute":null}]}
Enumerate the visible object types, not their colors.
{"tasks":[{"task_type":"listing","target":"image","attribute":null}]}
Which kinds of furniture are shown?
{"tasks":[{"task_type":"listing","target":"furniture","attribute":null}]}
What color is the train?
{"tasks":[{"task_type":"attribute","target":"train","attribute":"color"}]}
Describe the sofa's appearance.
{"tasks":[{"task_type":"attribute","target":"couch","attribute":"appearance"}]}
Copy the wording on this cup.
{"tasks":[{"task_type":"ocr","target":"cup","attribute":"text"}]}
If a book appears, transcribe its heading.
{"tasks":[{"task_type":"ocr","target":"book","attribute":"text"}]}
What is written on the banner?
{"tasks":[{"task_type":"ocr","target":"banner","attribute":"text"}]}
What is the cat doing?
{"tasks":[{"task_type":"complex","target":"cat","attribute":"action"}]}
Is the child running?
{"tasks":[{"task_type":"complex","target":"person","attribute":"action"}]}
Is the bicycle behind the person?
{"tasks":[{"task_type":"complex","target":"bicycle","attribute":"spatial_relationship"}]}
Which cup is nearest the plate?
{"tasks":[{"task_type":"complex","target":"cup","attribute":"spatial_relationship"}]}
Is it snowing in this scene?
{"tasks":[{"task_type":"complex","target":"image","attribute":"weather"}]}
Why has the car stopped?
{"tasks":[{"task_type":"complex","target":"car","attribute":"reasoning"}]}
What will the animal do next?
{"tasks":[{"task_type":"complex","target":"animal","attribute":"future outcome"}]}

How many different kinds of things are visible?
{"tasks":[{"task_type":"counting","target":"object categories","attribute":null}]}
List types of objects, not their individual properties.
{"tasks":[{"task_type":"listing","target":"image","attribute":null}]}
Identify the tools visible on the workbench.
{"tasks":[{"task_type":"listing","target":"tools","attribute":null}]}
Which flowers can be seen?
{"tasks":[{"task_type":"listing","target":"flowers","attribute":null}]}
What does the tablet screen say?
{"tasks":[{"task_type":"ocr","target":"tablet","attribute":"text"}]}
What does the road sign say?
{"tasks":[{"task_type":"ocr","target":"sign","attribute":"text"}]}
Read the label on the refrigerator if it is visible.
{"tasks":[{"task_type":"ocr","target":"refrigerator","attribute":"text"}]}
Why is the woman holding a bag?
{"tasks":[{"task_type":"complex","target":"person","attribute":"reasoning"}]}
Is the man waiting for a train?
{"tasks":[{"task_type":"complex","target":"person","attribute":"action"}]}
How is the cook using the knife?
{"tasks":[{"task_type":"complex","target":"person","attribute":"action"}]}
Count the cats and read the poster.
{"tasks":[{"task_type":"counting","target":"cat","attribute":null},{"task_type":"ocr","target":"poster","attribute":"text"}]}

Return the JSON only. /no_think
"""


# ==============================
# Structured Output Schema
# ==============================

TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "task_type": {
                        "type": "string",
                        "enum": TASK_TYPES
                    },
                    "target": {
                        "type": ["string", "null"]
                    },
                    "attribute": {
                        "type": ["string", "null"]
                    }
                },
                "required": [
                    "task_type",
                    "target",
                    "attribute"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["tasks"],
    "additionalProperties": False
}


# ==============================
# Local LLM
# ==============================

class LocalLLM:

    def __init__(self):

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        print("Loading Qwen3-0.6B...")

        self.model = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_gpu_layers=0,
            verbose=False
        )

        print("Qwen3-0.6B loaded successfully.")

    # ==============================
    # General Question Answering
    # ==============================

    def ask(self, question: str) -> str:

        response = self.model.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. "
                        "Answer clearly and concisely. "
                        "/no_think"
                    )
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            max_tokens=256,
            temperature=0.1
        )

        answer = (
            response["choices"][0]["message"]
            .get("content") or ""
        )

        return self._clean_response(answer)

    # ==============================
    # Semantic Task Classification
    # ==============================

    def understand_task(self, question: str) -> dict:

        from toolbar.profiler import (
            json_size_bytes,
            payload_size_bytes,
            save_stage_profile,
        )

        if not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        started = time.perf_counter()
        messages = [
            {
                "role": "system",
                "content": TASK_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": question
            }
        ]

        response = self.model.create_chat_completion(
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=0.0,
            response_format={
                "type": "json_object",
                "schema": TASK_SCHEMA
            }
        )

        raw_output = (
            response["choices"][0]["message"]
            .get("content") or ""
        )

        cleaned = self._clean_response(raw_output)

        if not cleaned:
            raise ValueError(
                "LLM returned an empty response."
            )

        try:
            plan = json.loads(cleaned)

        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON from LLM: {cleaned}"
            ) from error

        plan = self._normalize_plan(plan)

        self._validate_plan(plan)

        latency_ms = (time.perf_counter() - started) * 1000
        usage = response.get("usage") or {}
        profile = {
            "stage": "qwen_classification",
            "model": "Qwen",
            "input_payload_bytes": json_size_bytes(messages),
            "output_payload_bytes": payload_size_bytes(raw_output),
            "parsed_output_payload_bytes": json_size_bytes(plan),
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "latency_ms": round(latency_ms, 3)
        }
        save_stage_profile(profile)

        return plan

    # ==============================
    # Response Cleaning
    # ==============================

    @staticmethod
    def _clean_response(text: str) -> str:

        text = re.sub(
            r"<think>.*?</think>",
            "",
            text,
            flags=re.DOTALL
        )

        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text.strip(),
            flags=re.IGNORECASE
        )

        text = re.sub(
            r"\s*```$",
            "",
            text.strip()
        )

        return text.strip()

    # ==============================
    # Plan Normalization
    # ==============================

    @staticmethod
    def _normalize_plan(plan: dict) -> dict:

        if not isinstance(plan, dict):
            raise ValueError(
                "Task plan must be a JSON object."
            )

        tasks = plan.get("tasks")

        if not isinstance(tasks, list):
            raise ValueError(
                "Tasks must be a list."
            )

        for task in tasks:

            if not isinstance(task, dict):
                raise ValueError(
                    "Each task must be an object."
                )

            task_type = task.get("task_type")

            if isinstance(task_type, str):
                task_type = task_type.strip().lower()

            task["task_type"] = (
                task_type
                if task_type in TASK_TYPES
                else "complex"
            )

            for field in ("target", "attribute"):

                value = task.get(field)

                if isinstance(value, str):

                    value = value.strip()

                    if value.lower() in (
                        "null",
                        "none",
                        ""
                    ):
                        task[field] = None

                    else:
                        task[field] = value

            target = task.get("target")
            if (
                task["task_type"] == "ocr"
                and isinstance(target, str)
                and target.casefold() in {
                    "image", "picture", "scene", "photo",
                    "text", "texts", "word", "words",
                    "written text", "visible text", "readable text",
                    "visible words", "all text", "all visible text",
                    "all visible words"
                }
            ):
                task["target"] = "image"

        return plan

    # ==============================
    # Plan Validation
    # ==============================

    @staticmethod
    def _validate_plan(plan: dict):

        if set(plan.keys()) != {"tasks"}:
            raise ValueError(
                "Invalid top-level fields."
            )

        tasks = plan["tasks"]

        if not tasks:
            raise ValueError(
                "No tasks generated."
            )

        required_fields = {
            "task_type",
            "target",
            "attribute"
        }

        for index, task in enumerate(tasks):

            if not isinstance(task, dict):
                raise ValueError(
                    f"Task {index} must be an object."
                )

            if set(task.keys()) != required_fields:
                raise ValueError(
                    f"Task {index}: invalid fields."
                )

            if task["task_type"] not in TASK_TYPES:
                raise ValueError(
                    f"Task {index}: invalid task type."
                )

            for field in ("target", "attribute"):

                value = task.get(field)

                if value is not None and not isinstance(
                    value, str
                ):
                    raise ValueError(
                        f"Task {index}: invalid {field}."
                    )


# ==============================
# Model Loading Test
# ==============================

if __name__ == "__main__":
    llm = LocalLLM()