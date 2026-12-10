# jinfer-clipstral

[Mistral Multimodal Embed](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) for the JVM: text, images and video in one 1024-dimensional space.
Mistral's own name for the model is Clipstral, which this module and its GGUF architecture take.
GGUF weights: [QuixoticAI/Clipstral-1B-GGUF](https://huggingface.co/QuixoticAI/Clipstral-1B-GGUF), a non-official conversion of the official checkpoint.

The model is two encoders trained against each other: a text tower, and a vision tower with a temporal encoder for video.
A text lands next to the images and videos it describes, in more than one language.
An input is one text, one image or one video; there are no task prompts and no shorter widths.

## GGUF files

The model is two files, as every multimodal model is in llama.cpp.
The text tower is the model's GGUF (architecture `clipstral`, named as a text model, tokenizer embedded as Mistral's Tekken), and it embeds text alone.
The vision towers are an mmproj (architecture `clip`, `clip.projector_type = clipstral`, named as a clip encoder), attached as the `media` companion:

```java
LoadedEmbedder<?> embedder = Models.loadEmbedder(model, weights, Map.of("media", mmproj), null);
```

Each file states its tower's shape under the standard keys, and the model reads it from them.
Without the mmproj an image or a video is refused, naming the companion.

`scripts/clipstral-reference.py gguf <official-dir> <out-dir> [F32|Q8_0|Q4_0]` writes both files from the official checkpoint.
They are what the converter of llama.cpp's `clipstral` branch writes, plus two things llama.cpp computes neither of: the temporal encoder for video (`v.temporal.*` in the mmproj) and the trained logit scale (a key of the text file).
An mmproj from llama.cpp's own converter embeds images and refuses video.
The script's Q8_0 and Q4_0 are plain rounding, without calibration.

**A single GGUF with both towers** under the official checkpoint's parameter names, as [AtomicChat/Mistral-Multimodal-Embed-1B-GGUF](https://huggingface.co/AtomicChat/Mistral-Multimodal-Embed-1B-GGUF) publishes, loads too, without a companion.
Such a file carries no tokenizer: keep the repository's `tokenizer.json` in the same directory as the GGUF, and a load without it is refused with the path it looked at.
Its shape comes from the official checkpoint's `config.json`, as constants.

Every layout gives the token ids of Hugging Face `tokenizers`.

## Examples

These are the bodies of `ClipstralExamplesTest`, which runs them against real images and video frames.

```java
ModelStore hub = ModelStore.standard();
Arena weights = Arena.ofShared();
LoadedEmbedder<?> embedder = Models.loadEmbedder(
        hub.resolve("QuixoticAI/Clipstral-1B-GGUF:Q8_0"), weights,
        Map.of("media", hub.resolve("QuixoticAI/Clipstral-1B-GGUF/mmproj-Clipstral-1B-Q8_0.gguf")), null);
ContextState state = embedder.model().newState(4096);

/** One vector for one input: a String, an image or a video. */
float[] embed(Object input) {
    float[][] v = new float[1][];
    embedder.embed(state, List.of(input), embedder.dimension(), x -> v[0] = x);
    return v[0];
}

float score(float[] a, float[] b) {     // vectors are L2-normalized: dot = cosine
    float s = 0;
    for (int i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
}
```

Search, one text query over photos and a video:

```java
float[] photoOfCat = embed(ImageCodec.load(Path.of("cat.png")));
float[] photoOfDice = embed(ImageCodec.load(Path.of("dice.png")));
float[] video = embed(VideoCodec.ffmpeg().span(Path.of("clip.mp4"), 16));

float[] q = embed("colorful dice on a table");   // best: the photo of dice
```

Classification of an image against labels written as text:

```java
List<float[]> labels = List.of(embed("a photo of a cat"), embed("a photo of dice"));
float[] x = embed(ImageCodec.load(Path.of("dice.png")));   // best: "a photo of dice"

// the official logits: cosines at the model's trained temperature, ready for a softmax
float scale = ((Clipstral) embedder.model()).logitScale();
double cats = Math.exp(scale * score(x, labels.get(0)));
double dices = Math.exp(scale * score(x, labels.get(1)));
double probabilityOfDice = dices / (cats + dices);
```

Texts across languages, many at once:

```java
List<float[]> vectors = new ArrayList<>();
embedder.embedAll(state,
        List.of("a blue gift box", "синяя подарочная коробка", "the stock market fell"),
        vectors::add);
// score(vectors.get(0), vectors.get(1)) > score(vectors.get(0), vectors.get(2))
```

## Notes

- Cosines between a text and its image are small by design, around 0.2 against 0.0 for an unrelated one: rank them, or scale them with `logitScale()`, never threshold them at a fixed value.
- An image is resized as the official processor resizes it: its longer side to 448 pixels with the aspect ratio kept, by area averaging.
- A video is the frames you pass, in order, each resized to 224 pixels; the official example samples 16 from the first frame to the last, as `VideoCodec.span(video, 16)` does.
- `span` spaces its frames evenly in time and the official example evenly by frame number, so the two can pick neighbouring frames: the vector then differs a little (cosine 0.97 on a 10-second clip), the ranking of texts against it does not.
- For many texts, `embedder.embedAll(state, texts, consumer)` packs them into fewer passes than one `embed` each.
- Texts of any lengths pack back to back, without padding, and each keeps the vector it has alone.
- Texts and media sit apart in the space: two texts reach cosines of 0.4 to 0.9, a text and its image 0.1 to 0.2.
- So rank a query against one kind of document at a time: in a list that mixes texts and images, an unrelated text outranks the right image.
- This is the model, measured on the official code: it is trained to match a text with its image or video, never two texts, so unrelated sentences score 0.4 to 0.6 with each other. For text-to-text search, use a text embedding model.
- The state's `contextCapacity` bounds a text's tokens; images and video take their memory per call.
- A text is at most 8192 tokens. That limit is not the original model's, which names none: it is a practical one, set here.
- The model was trained on captions, and a text's vector mostly reflects its first few hundred tokens: split a long document into passages and embed each.

## Precision

`ClipstralParityTest` holds the port to the official model's own code: the tokens, the resized pixels, the rows after every layer of each tower, the vectors and the text-to-media logits.
On F32 weights every difference is rounding: the port is as close to a float64 run of the official code as that code's own float32 run is.
The published GGUFs are quantized, and the native kernels round a quantized matrix's inputs to 8 bits: vectors keep a cosine above 0.9997 with the official code over the same file.
`scripts/clipstral-reference.py` writes the references, over the official weights or over any GGUF's.
