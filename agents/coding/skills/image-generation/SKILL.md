---
name: image-generation
description: "Generate an illustration locally with the user's ComfyUI setup. Load it when the user asks for a generated image."
tools:
  - generate_image
---

# Local image generation

- Save generated images in the workspace root by default. Give generate_image a descriptive PNG filename. If the user specifies a folder, use it and make sure it exists before generating the image.
- In prompt, describe what the user asked for, with details from the conversation. A prompt-writing model may turn it into the final prompt; the result shows the final prompt as prompt and yours as chat_model_prompt.
- For requested illustrations, use generate_image with a descriptive prompt, an empty negative_prompt unless exclusions are useful, a size and seed, and a new PNG destination. Generation is local only. Missing ComfyUI setup requires user action; do not switch to a cloud service, install dependencies or download models as a workaround. Reference the saved PNG from Markdown when exporting a report. Label generated illustrations as such; they cannot establish research findings or replace calculated charts. Tool success verifies a decodable file, not visual quality or accurate text rendering. Memory cleanup failures stop the task; follow the reported recovery instructions before continuing.
