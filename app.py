"""Gradio demo app for Hugging Face Spaces (runs on free CPU tier)."""
import time
import gradio as gr
import shunya

tts = shunya.Shunya()

EXAMPLES = [
    ["Hello! The weather is lovely today, let us go out for a walk.", "en", "female", False],
    ["[sad] I thought it was all over... [breath] [very happy] But we actually did it!", "en", "male", False],
    ["नमस्ते! आज मौसम बहुत अच्छा है, चलो बाहर घूमने चलते हैं।", "hi", "female", False],
    ["[angry] मैंने तुमसे सुबह ही कहा था कि काम समय पर पूरा करना! [neutral] ठीक है, अब आराम से इसे सही कर लो।", "hi", "male", False],
    ["नमस्कार! आज हवामान खूप छान आहे, चला बाहेर फिरायला जाऊया.", "mr", "female", False],
    ["[happy] अरे वा! तुझी निवड झाली हे ऐकून खूप आनंद झाला! [surprised] खरंच, आज मोठी पार्टी द्यावी लागेल!", "mr", "male", False],
]


def synthesize(text, lang, voice, fast):
    if not text or not text.strip():
        raise gr.Error("Please enter some text to synthesize.")
    t0 = time.time()
    wav = tts.say(text.strip(), lang=lang, voice=voice, fast=fast)
    dt = time.time() - t0
    dur = len(wav) / shunya.SR
    return (shunya.SR, wav), f"Generated {dur:.1f}s of audio in {dt:.1f}s ({dur / max(dt, 1e-4):.2f}x RT)"


with gr.Blocks(title="ShunyaVoice v1") as demo:
    gr.Markdown(
        "# ShunyaVoice v1 — Multilingual Expressive TTS\n"
        "42M-parameter clean-room TTS for **English, Hindi, and Marathi** with inline emotion tags (`[happy]`, `[sad]`, `[angry]`, `[surprised]`, `[whisper]`, `[breath]`, `[pause]`). Runs on pure CPU."
    )
    with gr.Row():
        with gr.Column(scale=2):
            text_in = gr.Textbox(label="Text", lines=4, value=EXAMPLES[0][0])
            with gr.Row():
                lang_in = gr.Dropdown(["en", "hi", "mr"], value="en", label="Language")
                voice_in = gr.Dropdown(["female", "male"], value="female", label="Voice")
                fast_in = gr.Checkbox(value=False, label="Fast mode (8 steps)")
            btn = gr.Button("Generate Speech", variant="primary")
        with gr.Column(scale=1):
            audio_out = gr.Audio(label="Output (24 kHz)", type="numpy")
            status_out = gr.Textbox(label="Stats", interactive=False)

    btn.click(synthesize, [text_in, lang_in, voice_in, fast_in], [audio_out, status_out])
    gr.Examples(examples=EXAMPLES, inputs=[text_in, lang_in, voice_in, fast_in])

if __name__ == "__main__":
    demo.launch()
