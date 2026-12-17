"""
title: Look at image
author: cyberjaeger
credits: open-webui
version: 0.7.0
required_open_webui_version: 0.3.8
description: Lets a text-only model look at a picture of this chat again and answer ONE specific question about it, optionally about one region only. Part of the Vision Router MAX suite: the Vision Router MAX filter (0.7.0 or later) keeps the pictures in memory and does the looking; this file only hands the question over. Install it under Workspace > Tools with the id look_at_image, then attach it to the text model.
"""

import sys
from typing import Any, Awaitable, Callable, Optional

# The filter registers this holder module (see _bridge in the filter file); the tool and the filter run in the same
# Open WebUI process, so the name is all they need to find each other. Nothing is stored here.
_BRIDGE_NAME = "_vision_router_max_bridge"
_NOT_READY = (
    "LOOK FAILED: the Vision Router MAX filter (version 0.7.0 or later) has not handled a picture in this server "
    "since it started, so there is nothing to look at. Ask the user to send the picture again. "
    "Do not guess what the picture shows."
)


class Tools:
    def __init__(self):
        self.citation = False  # the answer is not a source to be quoted

    async def look_at_image(
        self,
        question: str,
        image: str = "",
        region: str = "",
        __user__: Optional[dict] = None,
        __metadata__: Optional[dict] = None,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Look at one of the pictures the user sent in this chat once more and answer ONE specific question about it.
        Use it when the picture analysis you were given lacks a detail, is unclear or contradicts itself: to read a label, check which box an arrow points to, count items or see what colour something is.
        Give a region to look at only a part of the picture; that is much sharper than looking at the whole picture. You get text only, never the picture itself.
        :param question: One specific question about the picture or the region, for example "What does the label of the third box say?". Write it in English even if the conversation is in another language: the vision model follows English questions best, and it still reads text in any language inside the picture.
        :param image: The picture number from the analysis (IMAGE 2 is "2"). Leave empty for the newest picture.
        :param region: Optional part of the picture: "x0,y0,x1,y1" in the pixels of the structure report (x to the right, y downward), or words such as "top half", "bottom right", "left third", "center". Leave empty for the whole picture.
        """
        bridge = sys.modules.get(_BRIDGE_NAME)
        look = getattr(bridge, "look", None)
        if look is None:
            return _NOT_READY
        try:
            return str(
                await look(
                    user=__user__,
                    metadata=__metadata__,
                    question=question,
                    image=image,
                    region=region,
                    emitter=__event_emitter__,
                )
            )
        except Exception as e:  # the main model gets text, never a traceback
            return (
                f"LOOK FAILED: unexpected error ({type(e).__name__}). "
                "Do not guess what the picture shows."
            )
