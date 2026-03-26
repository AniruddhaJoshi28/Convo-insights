
import sys

path = r'c:\Users\AniruddhaJoshi\OneDrive - Info Origin Technologies Pvt Ltd\Desktop\InfoRag_v2\inforag-v2\src\inforag\services\document_manager.py'

with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

# Replace insert_content_list calls that don't have allowed_fields
target = """                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                    )"""

replacement = """                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                        allowed_fields=allowed_fields,
                    )"""

# Also handle the one in insert_text / external-ocr path which has slightly different spacing or surroundings
# Actually, the target above should match most of them. 
# Let's count how many times it appears.
# We expect 4 more.

new_content = content.replace(target, replacement)

# Also handle the final one which might be different
target2 = """                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                        metadata=extra_metadata,
                    )""" # wait, this is the same.

with open(path, 'w', encoding='utf-8') as f:
    f.write(new_content)

print(f"Patched {content.count(target)} occurrences.")
