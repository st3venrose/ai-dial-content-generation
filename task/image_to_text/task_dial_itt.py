import asyncio
from io import BytesIO
from pathlib import Path

from task._models.custom_content import Attachment, CustomContent
from task._utils.constants import API_KEY, DIAL_URL, DIAL_CHAT_COMPLETIONS_ENDPOINT
from task._utils.bucket_client import DialBucketClient
from task._utils.model_client import DialModelClient
from task._models.message import Message
from task._models.role import Role

# RUN: python -m task.image_to_text.task_dial_itt

async def _put_image() -> Attachment:
    file_name = 'dialx-banner.png'
    image_path = Path(__file__).parent.parent.parent / file_name
    mime_type_png = 'image/png'
    #  1. Create DialBucketClient
    #  2. Open image file
    #  3. Use BytesIO to load bytes of image
    #  4. Upload file with client
    #  5. Return Attachment object with title (file name), url and type (mime type)
    async with DialBucketClient(API_KEY, DIAL_URL) as client:
        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()
            bytes_io = BytesIO(image_bytes)
            attachment = await client.put_file(file_name, mime_type_png, bytes_io)
            return Attachment(title=file_name, url=attachment["url"], type=mime_type_png)


async def start() -> None:
    #  1. Create DialModelClient
    #  2. Upload image (use `_put_image` method )
    #  3. Print attachment to see result
    #  4. Call chat completion via client with list containing one Message:
    #    - role: Role.USER
    #    - content: "What do you see on this picture?"
    #    - custom_content: CustomContent(attachments=[attachment])
    #  ---------------------------------------------------------------------------------------------------------------
    #  Note: This approach uploads the image to DIAL bucket and references it via attachment. The key benefit of this
    #        approach that we can use Models from different vendors (OpenAI, Google, Anthropic). The DIAL Core
    #        adapts this attachment to Message content in appropriate format for Model.
    #  TRY THIS APPROACH WITH DIFFERENT MODELS!
    #  Optional: Try upload 2+ pictures for analysis
    attachment = await _put_image()
    print(attachment)
    print("--------------------------------")

    client = DialModelClient(DIAL_CHAT_COMPLETIONS_ENDPOINT, "gemini-2.5-pro", API_KEY)
    response = client.get_completion(messages=[Message(role=Role.USER, content="What do you see on this picture?", custom_content=CustomContent(attachments=[attachment]))])
    print(response)


asyncio.run(start())
