from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Optional

from openai import OpenAI

if TYPE_CHECKING:
    from vllm import LLM

from .configs import ModelConfig


# global client
_CLIENTS = {}


def _sampling_params(**kwargs):
    try:
        from vllm import SamplingParams
    except ImportError as exc:
        raise RuntimeError("vLLM is required when a local engine is provided") from exc
    return SamplingParams(**kwargs)

def get_client(api_key: str, base_url: str) -> OpenAI:
    key = (api_key, base_url)
    if key not in _CLIENTS:
        _CLIENTS[key] = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
    return _CLIENTS[key]


def get_messages(prompt):
    messages = [
        # {
        #     "role": "system",
        #     "content": "You are a helpful assistant."
        # },
        {
            "role": "user",
            "content": prompt
        }
    ]

    return messages


def get_completion(
        prompt: str, 
        model_config: ModelConfig,
        engine: Optional[LLM]=None,
        ) -> str:
    

    messages = get_messages(prompt)
        
    if engine is not None:
        sampling_params = _sampling_params(
            temperature=model_config.temperature,
            top_p=model_config.top_p,
            max_tokens=model_config.max_tokens,
            stop=model_config.stop,
        )
        response = engine.chat(
            messages=[messages], 
            sampling_params=sampling_params
        )
        
        result = response[0].outputs[0].text
    else:

        client = get_client(api_key=model_config.api_key, base_url=model_config.base_url)
        
        # client = get_client(api_key=api_key, base_url=base_url)

        response = client.chat.completions.create(
            model=model_config.model_name,
            messages=messages,
            max_tokens=model_config.max_tokens,
            top_p=model_config.top_p,
            stop=model_config.stop,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            temperature=model_config.temperature,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        result = response.choices[0].message.content
    
    return result



def get_batch_completion(
        prompts: list[str], 
        model_config: ModelConfig,
        engine: Optional[LLM]=None,
        response_format: Optional[dict]=None,
        ) -> list[str]:
    

    messages_list = [get_messages(p) for p in prompts]


    if engine is not None:
        sampling_params = _sampling_params(
            temperature=model_config.temperature,
            top_p=model_config.top_p,
            max_tokens=model_config.max_tokens,
            stop=model_config.stop,
        )
        responses = engine.chat(
            messages=messages_list, 
            sampling_params=sampling_params
        )
        
        results = [responses.outputs[0].text for responses in responses]
    else:
        # client = get_client(api_key=api_key, base_url=base_url)

        client = get_client(api_key=model_config.api_key, base_url=model_config.base_url)
        

        def call_api(messages: list[dict]) -> str:
            
            response = client.chat.completions.create(
                    model=model_config.model_name,
                    messages=messages,
                    max_tokens=model_config.max_tokens,
                    top_p=model_config.top_p,
                    stop=model_config.stop,
                    temperature=model_config.temperature,
                    extra_body={
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    **({"response_format": response_format} if response_format is not None else {}),
                )
            
            return response.choices[0].message.content

        with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
            futures = [executor.submit(call_api, messages) for messages in messages_list]
            results = [future.result() for future in futures]
   
    return results


def _mean_token_probability(token_logprobs: list[float]) -> float:
    if not token_logprobs:
        return 1.0
    return math.exp(sum(token_logprobs) / len(token_logprobs))


def _vllm_generation_result(request_output: Any) -> tuple[str, float]:
    output = request_output.outputs[0]
    token_ids = getattr(output, "token_ids", ())
    cumulative_logprob = getattr(output, "cumulative_logprob", None)
    if cumulative_logprob is None or not token_ids:
        return output.text, 1.0
    return output.text, math.exp(cumulative_logprob / len(token_ids))


def _api_generation_result(choice: Any) -> tuple[str, float]:
    content = choice.message.content or ""
    logprob_content = getattr(getattr(choice, "logprobs", None), "content", None)
    if not logprob_content:
        return content, 1.0
    return content, _mean_token_probability([token.logprob for token in logprob_content])


def get_batch_completion_with_probabilities(
    prompts: list[str],
    model_config: ModelConfig,
    engine: Optional["LLM"] = None,
) -> list[tuple[str, float]]:
    """Generate one completion per prompt and return its mean token probability."""
    messages_list = [get_messages(prompt) for prompt in prompts]

    if engine is not None:
        sampling_params = _sampling_params(
            temperature=model_config.temperature,
            top_p=model_config.top_p,
            max_tokens=model_config.max_tokens,
            stop=model_config.stop,
            logprobs=1,
        )
        responses = engine.chat(messages=messages_list, sampling_params=sampling_params)
        return [_vllm_generation_result(response) for response in responses]

    client = get_client(api_key=model_config.api_key, base_url=model_config.base_url)

    def call_api(messages: list[dict]) -> tuple[str, float]:
        response = client.chat.completions.create(
            model=model_config.model_name,
            messages=messages,
            max_tokens=model_config.max_tokens,
            top_p=model_config.top_p,
            stop=model_config.stop,
            temperature=model_config.temperature,
            logprobs=True,
            top_logprobs=1,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        return _api_generation_result(response.choices[0])

    with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
        futures = [executor.submit(call_api, messages) for messages in messages_list]
        return [future.result() for future in futures]


def _choice_a_probability(logprobs: Any) -> float:
    """Read P(A) from the first generated token's top-logprob alternatives."""
    if not logprobs:
        return 0.0
    first = logprobs[0]
    alternatives = first.values() if isinstance(first, dict) else first
    probability = 0.0
    for alternative in alternatives:
        token = getattr(alternative, "decoded_token", None)
        if token is None:
            token = getattr(alternative, "token", "")
        if str(token).strip().upper() == "A":
            probability += math.exp(float(alternative.logprob))
    return min(probability, 1.0)


def get_batch_choice_a_probabilities(
    prompts: list[str],
    model_config: ModelConfig,
    top_logprobs: int = 20,
    engine: Optional["LLM"] = None,
) -> list[float]:
    """Return the evaluator probability of option A for each prompt."""
    messages_list = [get_messages(prompt) for prompt in prompts]

    if engine is not None:
        sampling_params = _sampling_params(
            temperature=0.0,
            max_tokens=1,
            logprobs=top_logprobs,
        )
        responses = engine.chat(messages=messages_list, sampling_params=sampling_params)
        return [_choice_a_probability(response.outputs[0].logprobs) for response in responses]

    client = get_client(api_key=model_config.api_key, base_url=model_config.base_url)

    def call_api(messages: list[dict]) -> float:
        response = client.chat.completions.create(
            model=model_config.model_name,
            messages=messages,
            max_tokens=1,
            temperature=0.0,
            logprobs=True,
            top_logprobs=top_logprobs,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        content = response.choices[0].logprobs.content
        alternatives = content[0].top_logprobs if content else []
        return _choice_a_probability([alternatives])

    with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
        futures = [executor.submit(call_api, messages) for messages in messages_list]
        return [future.result() for future in futures]



if __name__ == "__main__":

    print()

