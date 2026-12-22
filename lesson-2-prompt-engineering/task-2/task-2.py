import anthropic
import sys
import os
import dotenv
import json
import time
from dataclasses import dataclass, field
import yaml


@dataclass
class Response:
    run_id: str
    timestamp: str
    case_id: str
    question: str
    answer: str
    input_tokens: int
    output_tokens: int
    model: str
    response_time: float
    regulamin_version: str = ""
    system_version: str = ""

@dataclass
class Terms_Prompt:
    regulamin_ver: str
    regulamin_content: str

@dataclass
class System_Prompt:
    system_ver: str
    system_content: str

@dataclass
class Case:
    id: str
    question: str
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    expect_refusal: bool = False


def load_args(args) -> dict[str, str] | None:
    if len(args) == 0 or len(args) % 2 != 0:
        return None
    args_dict = {}
    for i in range(0, len(args), 2):
        flag, value = args[i], args[i + 1]
        if not flag.startswith("--") or value.startswith("--"):
            return None
        args_dict[flag[2:]] = value
    print(f"Wczytano argumenty: {args_dict}")
    return args_dict

def load_prompt(name: str, version: int) -> str | None:
    prompts_root_dir = "./prompts"
    allowed_subdirs = ["regulamin", "system"]
    
    if name not in allowed_subdirs:
        print(f"Nieznany podkatalog: {name}. Dozwolone: {allowed_subdirs}")
        raise ValueError(f"Nieznany podkatalog: {name}. Dozwolone: {allowed_subdirs}")
    
    filename = f"{name}/v{version}.md"
    file_opened = open(f"{prompts_root_dir}/{filename}", "r", encoding="utf-8")
    if not file_opened:
        print(f"Nie znaleziono pliku z promptem: {prompts_root_dir}/{filename}")
        raise FileNotFoundError(f"Nie znaleziono pliku z promptem: {prompts_root_dir}/{filename}")
    return file_opened.read()
    

def load_cases(file_path: str) -> list[Case]:
    with open(file_path, "r", encoding="utf-8") as f:
        cases = yaml.safe_load(f)
    return [Case(**case) for case in cases]

def normalize(text: str) -> str:
    return "".join( text.lower().strip())

def evaluate(answer: str, case) -> bool:
    
    broken_rules = {}
    
    for phrase in case.must_contain:
        if normalize(phrase) not in normalize(answer):
            broken_rules[f"must_contain_{phrase}"] = False
    
    for phrase in case.must_not_contain:
        if normalize(phrase) in normalize(answer):
            broken_rules[f"must_not_contain_{phrase}"] = False

    print(f"Case ID: {case.id}, Broken Rules: {broken_rules}")

    if len(broken_rules) == 0:
        return True
    else:
        return False

def write_response_to_file(response: Response, file_path: str):
    json_response = json.dumps(response.__dict__, ensure_ascii=False)
    with open(file_path, "a", encoding="utf-8") as file:
        file.write(json_response + "\n")

def run(client, terms_prompt: Terms_Prompt, system_prompt: System_Prompt):
    
    run_id = time.strftime("%Y%m%d-%H%M%S")        
    
    cases_file = "./cases.yaml"

    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)
    responses_file_name = f"{results_dir}/responses_{run_id}.jsonl"
    open(responses_file_name, "w", encoding="utf-8").close()
    
    default_model = "claude-haiku-5-5"
    
    cases = load_cases(cases_file)
    
    for case in cases:
        
        start_time = time.perf_counter()
        r = client.messages.create(
            model=default_model,
            max_tokens=2000,
            system=system_prompt.system_content,
            messages=[{"role": "user",
                    "content": f"<regulamin>\n{terms_prompt.regulamin_content}\n</regulamin>\n\n<pytanie>{case.question}</pytanie>"}],
        )
        stop_time = time.perf_counter()
        response_time = stop_time - start_time
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        
        response = Response(run_id, time.time(), case.id, case.question, text, r.usage.input_tokens, r.usage.output_tokens, default_model, response_time, terms_prompt.regulamin_ver, system_prompt.system_ver)
        write_response_to_file(response, f"{responses_file_name}")
       
        evaluation_result = evaluate(text, case)
        print(f"Case ID: {case.id}, Question: {case.question}, Evaluation Result: {evaluation_result}, Response: {text}")
        
        print(response)
        
if __name__ == "__main__":
    print("Wczytuję argumenty z linii poleceń...")

    args = load_args(sys.argv[1:])
    if (args is None):
        print("Nie podano argumentów w linii poleceń.")
        print("Użycie: python task-1.py --regulamin <wersja> --system <wersja>")
        exit(1)

    regulamin, system = None, None

    for key, value in args.items():
        print(f"Wczytuję prompt: {key} w wersji: {value}")
        if key == "regulamin":
            regulamin_content = load_prompt(key, int(value))
            regulamin_version = value
            regulamin = Terms_Prompt(regulamin_ver=regulamin_version, regulamin_content=regulamin_content)
        elif key == "system":
            system_content = load_prompt(key, int(value))
            system_version = value
            system = System_Prompt(system_ver=system_version, system_content=system_content)
        else:
            print(f"Nieznany argument: {key}. Dozwolone: regulamin, system")
            exit(1)

    if regulamin is None or system is None:
        print("Nie udało się wczytać promptów. Sprawdź argumenty i wersje.")
        exit(1)


    api_key = os.getenv("ANTHROPIC_API_KEY")
    
    if api_key is None:
        raise ValueError("Nie znaleziono klucza API w zmiennej środowiskowej ANTHROPIC_API_KEY")
    client = anthropic.Client(api_key=api_key)

    run(client, regulamin, system)