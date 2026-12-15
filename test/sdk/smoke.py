"""Official SDK against a synthetic local gateway. No Google credentials/network."""
import json
import os
from openai import OpenAI
from importlib.metadata import version
assert version('openai') == '2.48.0', 'Use the pinned SDK test environment'
api_key = os.environ['FIXTURE_KEY']
base_root = os.environ['FIXTURE_BASE'].rstrip('/')
client = OpenAI(api_key=api_key, base_url=base_root + '/v1', max_retries=0)
tool = {'type': 'function', 'function': {'name': 'fixture_lookup', 'parameters': {'type': 'object', 'properties': {'key': {'type': 'string'}}, 'required': ['key'], 'additionalProperties': False}}}
messages = [{'role': 'user', 'name': 'sdk_caller', 'content': 'Synthetic request'}]
common_chat = {'user': 'sdk-user-1', 'metadata': {'client': 'python-sdk', 'note': '中文' * 100}, 'stop': ['END'], 'n': 1, 'service_tier': 'auto'}
common_resp = {'user': 'sdk-user-1', 'metadata': {'client': 'python-sdk', 'note': '中文' * 100}, 'service_tier': 'auto', 'truncation': 'auto'}
assert client.models.list().data[0].id == 'gemini-neon'
first = client.chat.completions.create(model='gemini-neon', messages=messages, tools=[tool], **common_chat)
call = first.choices[0].message.tool_calls[0]
assert call.function.name == 'fixture_lookup'
second = client.chat.completions.create(model='gemini-argon', tools=[tool], messages=messages + [first.choices[0].message.model_dump(exclude_none=True), {'role': 'tool', 'tool_call_id': call.id, 'content': 'Synthetic caller output'}], **common_chat)
assert second.choices[0].message.content == 'Synthetic final'
assert second.model == 'gemini-neon'
stream = client.chat.completions.create(model='gemini-neon', messages=messages, tools=[tool], stream=True, **common_chat)
assert any(chunk.choices and chunk.choices[0].delta.tool_calls for chunk in stream)
response_tool = {'type': 'function', **tool['function']}
r = client.responses.create(model='gemini-neon', input='Synthetic request', tools=[response_tool], **common_resp)
rcall = next(item for item in r.output if item.type == 'function_call')
rr = client.responses.create(model='gemini-neon', tools=[response_tool], input=[{'role': 'user', 'content': 'Synthetic request'}] + [item.model_dump(exclude_none=True) for item in r.output] + [{'type': 'function_call_output', 'call_id': rcall.call_id, 'output': 'Synthetic caller output'}], **common_resp)
assert rr.output_text == 'Synthetic response final'
stream = client.responses.create(model='gemini-neon', input='Synthetic request', tools=[response_tool], stream=True, **common_resp)
types = [event.type for event in stream]
assert 'response.function_call_arguments.done' in types
assert 'response.completed' in types

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

if genai is not None:
    assert version('google-genai') == '3.9.0', 'Use the pinned SDK test environment'
    retry_kw = {'retry_options': genai_types.HttpRetryOptions(attempts=1)} if hasattr(genai_types, 'HttpRetryOptions') else {}
    g_beta = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(base_url=base_root, api_version='v1beta', **retry_kw),
    )
    listed_models = [m.name for m in g_beta.models.list()]
    assert 'models/gemini-neon' in listed_models
    fetched_model = g_beta.models.get(model='gemini-neon')
    assert fetched_model.name == 'models/gemini-neon'
    counted = g_beta.models.count_tokens(model='gemini-neon', contents='Synthetic request')
    assert counted.total_tokens and counted.total_tokens > 0

    g_text = g_beta.models.generate_content(model='gemini-neon', contents='Synthetic request')
    assert g_text.text and g_text.text.strip()

    g_stream_text = ''.join(
        chunk.text or ''
        for chunk in g_beta.models.generate_content_stream(model='gemini-neon', contents='Synthetic request')
    )
    assert g_stream_text and g_stream_text.strip()

    gemini_tool = genai_types.Tool(
        function_declarations=[
            genai_types.FunctionDeclaration(
                name='fixture_lookup',
                description='Synthetic lookup',
                parameters=genai_types.Schema(
                    type=genai_types.Type.OBJECT,
                    properties={'key': genai_types.Schema(type=genai_types.Type.STRING)},
                    required=['key'],
                ),
            )
        ]
    )
    g_call = g_beta.models.generate_content(
        model='gemini-neon',
        contents='Synthetic request',
        config=genai_types.GenerateContentConfig(tools=[gemini_tool]),
    )
    assert g_call.function_calls and g_call.function_calls[0].name == 'fixture_lookup'
    fc = g_call.function_calls[0]
    assert fc.args == {'key': 'sample'}
    fn_resp_part = genai_types.Part(
        function_response=genai_types.FunctionResponse(
            id=getattr(fc, 'id', None),
            name=fc.name,
            response={'result': 'Synthetic caller output'},
        )
    )
    g_after_tool = g_beta.models.generate_content(
        model='gemini-neon',
        contents=[
            genai_types.Content(role='user', parts=[genai_types.Part.from_text(text='Synthetic request')]),
            g_call.candidates[0].content,
            genai_types.Content(role='user', parts=[fn_resp_part]),
        ],
        config=genai_types.GenerateContentConfig(tools=[gemini_tool]),
    )
    assert g_after_tool.text and g_after_tool.text.strip()

    g_json = g_beta.models.generate_content(
        model='gemini-neon',
        contents='Synthetic request',
        config=genai_types.GenerateContentConfig(response_mime_type='application/json'),
    )
    parsed_json = json.loads(g_json.text)
    assert isinstance(parsed_json, dict) and parsed_json.get('ok') is True

    # Default v1 client (no api_version override) must work directly against base_root.
    g_v1 = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(base_url=base_root, **retry_kw),
    )
    g_v1_res = g_v1.models.generate_content(model='gemini-neon', contents='Synthetic request')
    assert g_v1_res.text and g_v1_res.text.strip()
    print('python_sdk_models_chat_json_sse_responses_json_sse_gemini_genai_and_tool_results=passed')
else:
    print('python_sdk_models_chat_json_sse_responses_json_sse_and_tool_results=passed')
