import asyncio
import base64
from pathlib import Path

from task._utils.constants import API_KEY, DIAL_CHAT_COMPLETIONS_ENDPOINT
from task._utils.model_client import DialModelClient, Message
from task._models.role import Role
from task.image_to_text.openai.message import ContentedMessage, TxtContent, ImgContent, ImgUrl

# RUN: python -m task.image_to_text.openai.task_openai_itt

async def _get_base64_image(image_path: Path) -> str:
    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()
    return base64.b64encode(image_bytes).decode('utf-8')

async def _call_dial_with_base64_image(client, base64_image) -> Message:
    return client.get_completion(messages=[
        ContentedMessage(role=Role.USER,
                         content=[
                             TxtContent(text="What is in this image?"),
                             ImgContent(image_url=ImgUrl(url=f"data:image/png;base64,{base64_image}"))
                        ])
                    ])

async def _call_dial_with_url(client, url) -> Message:
    return client.get_completion(messages=[
        ContentedMessage(role=Role.USER,
                         content=[
                            TxtContent(text="What is in this image?"),
                            ImgContent(image_url=ImgUrl(url=url))
                        ])
                    ])

async def start() -> None:
    project_root = Path(__file__).parent.parent.parent.parent
    image_path = project_root / "dialx-banner.png"
    #  1. Create DialModelClient
    #  2. Call client to analise image:
    #    - try with base64 encoded format
    #    - try with URL: https://a-z-animals.com/media/2019/11/Elephant-male-1024x535.jpg
    #  ----------------------------------------------------------------------------------------------------------------
    #  Note: This approach embeds the image directly in the message as base64 data URL! Here we follow the OpenAI
    #        Specification but since requests are going to the DIAL Core, we can use different models and DIAL Core
    #        will adapt them to format Gemini or Anthropic is using. In case if we go directly to
    #        the https://api.anthropic.com/v1/complete we need to follow Anthropic request Specification (the same for gemini)
    client = DialModelClient(DIAL_CHAT_COMPLETIONS_ENDPOINT, "gpt-4o", API_KEY)
    base64_image = await _get_base64_image(image_path)
    response = await _call_dial_with_base64_image(client, base64_image)
    print(response)

    response = await _call_dial_with_url(client, "https://a-z-animals.com/media/2019/11/Elephant-male-1024x535.jpg")
    print(response)


asyncio.run(start())