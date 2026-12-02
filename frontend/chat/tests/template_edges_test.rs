use serde_json::json;
use tessera_chat::{
    FunctionCall, Message, RenderOptions, ResponseEvent, ResponseParser, Template, ToolCall,
};

#[test]
fn tojson_ascii_escape() {
    let src = "{{ tools[0] | tojson(ensure_ascii=True) }}|\
               {{ tools[1] | tojson(ensure_ascii=True, indent=2) }}|\
               {{ tools[0] | tojson(ensure_ascii=True, indent=36) }}";
    let tmpl = Template::new(src.into()).unwrap();
    let tools = [json!({"ok": "plain"}), json!({"jp": "日本", "em": "🚀"})];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let got = tmpl.render_options(&[], &opts).unwrap();
    let parts: Vec<&str> = got.split('|').collect();
    assert_eq!(parts[0], r#"{"ok": "plain"}"#);
    assert_eq!(
        parts[1],
        "{\n  \"jp\": \"\\u65e5\\u672c\",\n  \"em\": \"\\ud83d\\ude80\"\n}"
    );
    let pad = " ".repeat(36);
    assert_eq!(parts[2], format!("{{\n{pad}\"ok\": \"plain\"\n}}"));
}

#[test]
fn generation_and_args() {
    // Plain word "generation" without Jinja tag stays intact.
    let kept = Template::new("next generation: {{ messages[0].content }}".into()).unwrap();
    let msg = [Message::text("user", "ok")];
    assert_eq!(kept.render(&msg, true).unwrap(), "next generation: ok");

    // Template joining arguments as text triggers stringification retry.
    let src = "{% for m in messages %}{% for tc in m.tool_calls %}\
               {{ tc.function.name }}:{{ tc.function.arguments + '!' }}{% endfor %}{% endfor %}";
    let tmpl = Template::new(src.into()).unwrap();
    let call = ToolCall {
        id: None,
        kind: "function".into(),
        function: FunctionCall {
            name: "f".into(),
            arguments: json!({"a": 1}),
        },
    };
    let m = Message {
        role: "assistant".into(),
        tool_calls: Some(vec![call]),
        ..Default::default()
    };
    assert_eq!(tmpl.render(&[m], true).unwrap(), "f:{\"a\":1}!");
}

#[test]
fn tojson_sort_and_separators() {
    let src = "{{ tools[0] | tojson(sort_keys=true, separators=(',', ':')) }}|\
               {{ tools[0] | tojson(sort_keys=false, separators=(',', ':')) }}|\
               {{ tools[0] | tojson(sort_keys=true, indent=2, separators=(',', ':')) }}";
    let tmpl = Template::new(src.into()).unwrap();
    let tools = [json!({"b": {"z": 1, "a": 2}, "a": [3, 1]})];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let got = tmpl.render_options(&[], &opts).unwrap();
    let parts: Vec<&str> = got.split('|').collect();
    assert_eq!(parts[0], r#"{"a":[3,1],"b":{"a":2,"z":1}}"#);
    assert_eq!(parts[1], r#"{"b":{"z":1,"a":2},"a":[3,1]}"#);
    assert_eq!(
        parts[2],
        "{\n  \"a\":[\n    3,\n    1\n  ],\n  \"b\":{\n    \"a\":2,\n    \"z\":1\n  }\n}"
    );
    let bad = Template::new("{{ tools | tojson(separators=(',',)) }}".into()).unwrap();
    assert!(bad.render_options(&[], &opts).is_err());
}

#[test]
fn framed_response_parser() {
    let chat_src = concat!(
        "{%- if tools -%}",
        "{{- '<|message_system|>tool_declare<|content_xml|>' ~ (tools | tojson(sort_keys=true, separators=(',', ':'))) ~ '<|end_message|>' -}}",
        "{%- endif -%}",
        "{%- for m in messages -%}",
        "{%- if m.role == 'assistant' and m.tool_calls -%}",
        "{%- for tc in m.tool_calls -%}",
        "{%- if tc.function.arguments is string -%}{{- raise_exception('string args') -}}{%- endif -%}",
        "{{- '<|message_model|>' ~ tc.function.name ~ '<|content_invoke_tool_json|>{\"name\":' ~ (tc.function.name | tojson(sort_keys=true, separators=(',', ':'))) ~ ',\"args\":{' -}}",
        "{%- for k, v in tc.function.arguments | dictsort(case_sensitive=true) -%}",
        "{{- (k | tojson) ~ ':' ~ (v | tojson(separators=(',', ':'))) -}}{%- if not loop.last -%},{%- endif -%}",
        "{%- endfor -%}{{- '}}<|end_message|>' -}}",
        "{%- endfor -%}{%- else -%}",
        "{{- '<|message_' ~ m.role ~ '|><|content_text|>' ~ (m.content or '') ~ '<|end_message|>' -}}",
        "{%- endif -%}{%- endfor -%}",
    );
    let tmpl = Template::new(chat_src.into()).unwrap();
    let tools = [json!({"z": 1, "name": "report_word"})];
    let call = ToolCall {
        id: Some("c1".into()),
        kind: "function".into(),
        function: FunctionCall {
            name: "report_word".into(),
            arguments: json!({"b": 2, "a": "amber"}),
        },
    };
    let history = [
        Message::text("user", "call it"),
        Message {
            role: "assistant".into(),
            tool_calls: Some(vec![call]),
            ..Default::default()
        },
        Message {
            role: "tool".into(),
            content: Some("ok".into()),
            tool_call_id: Some("c1".into()),
            ..Default::default()
        },
    ];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let rendered = tmpl.render_options(&history, &opts).unwrap();
    assert!(rendered.contains(r#"[{"name":"report_word","z":1}]"#));
    assert!(rendered.contains(
        r#"<|message_model|>report_word<|content_invoke_tool_json|>{"name":"report_word","args":{"a":"amber","b":2}}<|end_message|>"#
    ));

    let cfg = r#"{"response_template":{"fields":{
      "reasoning_content":{"open_pattern":"(?:<\\|message_model\\|>[^<]*)?<\\|content_thinking\\|>","close":"<|end_message|>","repeats":true,"content":"text"},
      "content":{"open_pattern":"(?:<\\|message_model\\|>[^<]*)?<\\|content_(?:text|tool_error|invoke_tool_text)\\|>","close":"<|end_message|>","repeats":true,"content":"text"},
      "tool_calls":{"open_pattern":"(?:<\\|message_model\\|>[^<]*)?<\\|content_invoke_tool_json\\|>","close":"<|end_message|>","repeats":true,"content":"json",
        "transform":{"type":"function","function":{"name":"{content.name}","arguments":"{content.args}"}}}
    }}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    let m = parser.markers();
    assert_eq!(m.think_open, ["<|content_thinking|>"]);
    assert_eq!(m.call_open, ["<|content_invoke_tool_json|>"]);
    assert_eq!(m.think_close, ["<|end_message|>"]);
    assert_eq!(
        parser.call_prefix(Some("report_word")).as_deref(),
        Some(
            r#"<|message_model|>report_word<|content_invoke_tool_json|>{"name":"report_word","args":"#
        )
    );

    let pieces = [
        "<|mes",
        "sage_model|><|content_",
        "thinking|>plan<|end_",
        "message|><|message_model|><|content_text|>hi ",
        "there<|end_message|><|message_model|>report_",
        "word<|content_invoke_tool_json|>{\"name\":\"report_word\",\"args\":",
        "{\"word\":\"am",
        "ber\"}}<|end_message|><|message_model|>ping<|content_invoke_tool_json|>",
        "{\"name\":\"ping\"}<|end_message|><|message_model|><|content_text|>done<|end_message|>",
    ];
    let mut stream = parser.stream(true, false);
    let mut events = Vec::new();
    for piece in pieces {
        stream.push(piece, &mut events);
    }
    stream.finish(&mut events);
    assert!(
        events.iter().any(
            |e| matches!(e, ResponseEvent::ToolCallStart { name, .. } if name == "report_word")
        )
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ResponseEvent::ToolCallArgs(s) if s.contains("am")))
    );
    let joined = pieces.concat();
    let parsed = parser.parse(&joined, true, false);
    assert_eq!(parsed.reasoning, "plan");
    assert_eq!(parsed.content, "hi theredone");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].function.name, "report_word");
    assert_eq!(
        parsed.tool_calls[0].function.arguments,
        json!({"word": "amber"})
    );
    assert_eq!(parsed.tool_calls[1].function.name, "ping");
    assert_eq!(parsed.tool_calls[1].function.arguments, json!({}));
}

#[test]
fn glm53_multimodal_thinking() {
    use tessera_chat::{Message, MessagePart, RenderOptions, ResponseParser, Template};
    let glm53_src = concat!(
        "[gMASK]<sop>",
        "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}",
        "{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}",
        "{%- if tools -%}<tool_call><arg_key>{%- endif -%}",
        "{%- for m in messages -%}",
        "{%- if m.role == 'user' -%}<|user|>",
        "{%- if m.content is string -%}{{ m.content }}",
        "{%- else -%}{%- for item in m.content -%}",
        "{%- if item.type == 'text' -%}{{ item.text }}",
        "{%- elif item.type in ['image', 'image_url'] -%}<reminder>You are unable to process this image.</reminder>",
        "{%- endif -%}{%- endfor -%}{%- endif -%}",
        "{%- endif -%}{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|assistant|>{{- '<think>' -}}{%- endif -%}"
    );
    let t = Template::new(glm53_src.into()).unwrap();
    let parser = ResponseParser::builtin(&t).unwrap().unwrap();
    let mark = "<|image|>";
    let wrap = "<|begin_of_image|><|image|><|end_of_image|>";

    // Text-only keeps Reasoning Effort and trailing open <think>.
    let text_msg = [Message::text("user", "2+2?")];
    let low = RenderOptions {
        reasoning_effort: Some("low"),
        ..Default::default()
    };
    let (txt_out, txt_ord) = t.render_multimodal(&text_msg, &low, mark, wrap).unwrap();
    assert!(txt_ord.is_empty());
    assert_eq!(
        txt_out,
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>2+2?<|assistant|><think>"
    );
    assert!(parser.starts_thinking(&txt_out));

    // Sentinel fallback closes <think> by default and with reasoning_effort.
    let img_msg = [Message {
        role: "user".into(),
        parts: Some(vec![
            MessagePart::ImageUrl {},
            MessagePart::Text {
                text: "List shapes".into(),
            },
        ]),
        ..Message::default()
    }];
    let want_closed = "[gMASK]<sop><|user|><|begin_of_image|><|image|><|end_of_image|>List shapes<|assistant|><think></think>";
    for opts in [
        RenderOptions::default(),
        low,
        RenderOptions {
            think: Some(false),
            ..Default::default()
        },
    ] {
        let (out, ord) = t.render_multimodal(&img_msg, &opts, mark, wrap).unwrap();
        assert_eq!((out.as_str(), ord.as_slice()), (want_closed, &[0][..]));
        assert!(!parser.starts_thinking(&out));
    }

    // Explicit enable_thinking=true preserves open <think> on multimodal prompts.
    let force_think = RenderOptions {
        think: Some(true),
        reasoning_effort: Some("low"),
        ..Default::default()
    };
    let (open_out, open_ord) = t
        .render_multimodal(&img_msg, &force_think, mark, wrap)
        .unwrap();
    assert_eq!(open_ord, [0]);
    assert_eq!(
        open_out,
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|><|begin_of_image|><|image|><|end_of_image|>List shapes<|assistant|><think>"
    );
    assert!(parser.starts_thinking(&open_out));

    // Native multimodal templates keep their own <think> state.
    let native_think = Template::new(
        "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% else %}<|image|>{% endif %}{% endfor %}{% endif %}{% endfor %}<|assistant|><think>".into(),
    )
    .unwrap();
    let (nat_out, nat_ord) = native_think
        .render_multimodal(&img_msg, &RenderOptions::default(), mark, wrap)
        .unwrap();
    assert_eq!(nat_ord, [0]);
    assert!(parser.starts_thinking(&nat_out));
}

#[test]
fn ergo_response_template() {
    let chat_src = concat!(
        "{%- macro schema_of(parameters) -%}",
        "{%- set schema = namespace(value={}) -%}",
        "{%- if 'type' not in parameters -%}{%- set schema.value = {'type': 'object'} -%}",
        "{%- if 'properties' not in parameters -%}{%- set schema.value = dict(schema.value, properties={}) -%}{%- endif -%}{%- endif -%}",
        "{%- for key, value in parameters.items() -%}",
        "{%- set schema.value = dict(schema.value, **{key: value}) -%}",
        "{%- endfor -%}",
        "{{- schema.value | tojson(ensure_ascii=false, separators=(',', ':'), sort_keys=false) -}}",
        "{%- endmacro -%}",
        "{%- if messages | selectattr('role', 'in', ['system', 'developer']) | list | length == 0 -%}System<ctrl0>default{%- if tools -%}{{- schema_of(tools[0].function.parameters) -}}{%- endif -%}<ctrl100>{%- endif -%}",
        "{%- for m in messages -%}{{- '\n' ~ m.role ~ '<ctrl0>' ~ (m.content or '') ~ '<ctrl100>' -}}",
        "{%- if m.role == 'assistant' and m.tool_calls -%}",
        "{%- set ids = m.tool_calls | selectattr('id', 'defined') | map(attribute='id') | unique | list -%}",
        "{%- for cid in ids -%}[{{ cid }}]{%- endfor -%}",
        "{%- endif -%}{%- endfor -%}",
        "{%- if add_generation_prompt -%}{{- '\nAssistant<ctrl0><ctrl1>' -}}{%- endif -%}",
    );
    let tmpl = Template::new(chat_src.into()).unwrap();
    let tools = [json!({"type": "function", "function": {
        "name": "ping",
        "parameters": {"properties": {"x": {"type": "integer"}}}
    }})];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let history = [
        Message::text("user", "hi"),
        Message {
            role: "assistant".into(),
            tool_calls: Some(vec![ToolCall {
                id: Some("c1".into()),
                kind: "function".into(),
                function: FunctionCall {
                    name: "ping".into(),
                    arguments: json!({"x": 1}),
                },
            }]),
            ..Default::default()
        },
    ];
    let rendered = tmpl.render_options(&history, &opts).unwrap();
    assert!(rendered.contains(r#"{"type":"object","properties":{"x":{"type":"integer"}}}"#));
    assert!(rendered.contains("[c1]"));

    let cfg = r#"{"response_template":{"defaults":{"role":"assistant"},"start_anchor":"Assistant<ctrl0>","fields":{
      "reasoning_content":{"open":"<ctrl1>","close":"<ctrl2>","content":"text"},
      "tool_calls":{"open":"<ctrl3>","close":"<ctrl4>","repeats":true,"content":"json","transform":{"type":"function","function":"{content}"}},
      "content":{"close":["<ctrl100>","<eos>"],"content":"text","repeats":true,"join":""}
    }}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    assert!(parser.starts_thinking(&rendered));
    let raw = "think<ctrl2>hello<ctrl3>{\"name\":\"ping\",\"arguments\":{\"x\":1}}<ctrl4><ctrl100>";
    let parsed = parser.parse(raw, true, true);
    assert_eq!(
        (parsed.reasoning.as_str(), parsed.content.as_str()),
        ("think", "hello")
    );
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].function.name, "ping");
    assert_eq!(parsed.tool_calls[0].function.arguments, json!({"x": 1}));
    assert_eq!(
        parser.call_prefix(Some("ping")).as_deref(),
        Some(r#"<ctrl3>{"name": "ping", "arguments": "#)
    );
}
