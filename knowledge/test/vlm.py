from knowledge.utils.clients.ai_clients import AIClients


final_context_for_vlm=''
vlm_client = AIClients.get_vlm_client()
md_name=''
completion = vlm_client.chat.completions.create(
                model='qwen3.7-flash',
                messages=[{
                    'role': 'user',
                    'content': [
                        {
                            'type': 'text',
                            'text': (f"任务：为Markdown文档中的图片生成一个简短的中文标题。\n"
                                    f"背景信息：\n"
                                    f"  1. 所属文档标题：\"{md_name}\"\n"
                                    f"  2. 图片上下文：{final_context_for_vlm}\n"
                                    f"请结合图片内容和上述上下文信息，"
                                    f"用中文简要总结这张图片的内容，"
                                    f"生成一个精准的中文标题摘要（不要包含图片二字）。"
                            )
                        }
                    ]
                }],
            )
print(completion)
