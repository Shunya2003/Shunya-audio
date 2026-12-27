# ShunyaVoice

I wanted an expressive voice model that speaks more than one language, is open source, and is small. So I made one.

ShunyaVoice speaks Hindi, Marathi and English. You can change the emotion in the middle of a line:

`[sad] I thought it was all over... [very happy] But we actually did it!`

It's about 86 MB and runs on a normal computer, no graphics card needed. I trained it from scratch, mostly on Google Colab.

It isn't perfect. It can still sound a bit robotic, and it gets some names wrong. If you try it, tell me what sounds off, especially in Hindi or Marathi.

— ShunyaVoice

Model files: [Hugging Face](https://huggingface.co/Shunya2003/ShunyaVoice-v1)

## Listen

| Voice | Line | |
| :--- | :--- | :--- |
| English, sad to happy | `[sad]` I thought we missed the last train... `[happy]` Wait, it is still on platform four! Let us run! | [play](https://huggingface.co/Shunya2003/ShunyaVoice-v1/blob/main/samples/en_female_emo.wav) |
| Hindi, happy to calm | `[happy]` अरे वाह! आज तो बहुत अच्छी खबर मिली है। `[neutral]` चलो शाम को मिलकर जश्न मनाते हैं। | [play](https://huggingface.co/Shunya2003/ShunyaVoice-v1/blob/main/samples/hi_male_emo.wav) |
| Marathi, happy to calm | `[happy]` अरे वा! ही बातमी ऐकून खूप आनंद झाला. `[neutral]` आज संध्याकाळी आपण नक्की भेटूया. | [play](https://huggingface.co/Shunya2003/ShunyaVoice-v1/blob/main/samples/mr_male_emo.wav) |
| English, female | Honestly, I did not expect the meeting to run that long, so let us grab a quick coffee before we head back. | [play](https://huggingface.co/Shunya2003/ShunyaVoice-v1/blob/main/samples/en_female.wav) |
| English, male | The same line, male voice. | [play](https://huggingface.co/Shunya2003/ShunyaVoice-v1/blob/main/samples/en_male.wav) |
| Hindi, female | नमस्ते! आज मौसम बहुत अच्छा है, चलो बाहर घूमने चलते हैं। | [play](https://huggingface.co/Shunya2003/ShunyaVoice-v1/blob/main/samples/hi_female.wav) |
| Marathi, female | नमस्कार! आज हवामान खूप छान आहे, चला बाहेर फिरायला जाऊया. | [play](https://huggingface.co/Shunya2003/ShunyaVoice-v1/blob/main/samples/mr_female.wav) |

## Try it

[Open the Colab notebook](https://colab.research.google.com/github/Shunya2003/Shunya-audio/blob/main/demo_colab.ipynb), run the first cell, then type your own line in the second. The free CPU runtime is enough.

## Use it on your computer

```bash
git clone https://github.com/Shunya2003/Shunya-audio.git
cd Shunya-audio
pip install -r requirements.txt
python3 shunya.py "[happy] अरे वाह! आज तो बहुत अच्छी खबर मिली है।" --lang hi --voice male --out hello.wav
```

The model files download from [Hugging Face](https://huggingface.co/Shunya2003/ShunyaVoice-v1) the first time you run it. `--lang` is `hi`, `mr` or `en`, `--voice` is `female` or `male`, and `--fast` is quicker but can sound a little rougher.

From Python:

```python
import shunya

tts = shunya.Shunya()
wav = tts.say("[happy] अरे वा! तुझी निवड झाली हे ऐकून खूप आनंद झाला!", lang="mr", voice="male")
shunya.save("out.wav", wav)
```

## Emotions you can use

Put a tag before the words it should change. It stays on until the next one.

- Moods: `[neutral]` `[happy]` `[excited]` `[sad]` `[tearful]` `[angry]` `[fearful]` `[disgusted]` `[surprised]` `[worried]` `[tender]` `[thoughtful]` `[curious]` `[confident]` `[embarrassed]` `[nervous]`
- Stronger or lighter: `[very happy]` `[slightly sad]`
- How it's said: `[whisper]` `[slow]` `[fast]` `[soft]` `[loud]` `[stammering]`, and `[normal]` to go back
- Pauses and voices: `[breath]` `[pause]` `[male]` `[female]`

Some moods, like worried or embarrassed, are mixed from the basic ones, so they are rougher.

## What it's bad at

- It can sound robotic, more in some lines than others.
- Names and new words, like "ChatGPT", can come out wrong.
- It can't laugh, cry or sing.

## Trained on

- English: [HiFi-TTS](https://www.openslr.org/109/), [LibriTTS-R](https://www.openslr.org/141/) and [VCTK](https://datashare.ed.ac.uk/handle/10283/3443) (CC BY 4.0), [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (ODbL 1.0)
- Hindi and Marathi: [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) by AI4Bharat (CC BY 4.0)

Thank you to everyone who recorded and shared these.

The timing of each sound in the Hindi and Marathi clips was worked out with Meta's [MMS_FA](https://docs.pytorch.org/audio/2.8.0/generated/torchaudio.pipelines.MMS_FA.html) aligner, which is CC BY-NC 4.0 (non-commercial). It isn't inside this model, but look into that before using ShunyaVoice in a paid product.

## Technical details

| Part | File | Size | What it does |
| :--- | :--- | :--- | :--- |
| AcousticFlowV1 | `voice.pt` | 29.6M parameters, 59 MB | Turns text into a mel spectrogram (flow matching) |
| Vocos37V5 | `vocoder.pt` | 11.3M parameters, 23 MB | Turns the spectrogram into 24 kHz sound |
| ProsodyFlowV1 | `melody.pt` | 2.2M parameters, 4 MB | Chooses the melody and timing |

## What's next

1. A better vocoder, so it sounds less robotic
2. A faster version that needs fewer steps
3. Running it in the browser

## License

Apache 2.0. See the note under "Trained on" about commercial use.
