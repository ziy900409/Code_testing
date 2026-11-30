"""Synthetic sample addresses; no laboratory identifiers or values."""
def build():
    spans = [dict(start=0,stop=2,payload_offset=96,chunk_offset=0,descriptor_offset=40),
             dict(start=2,stop=5,payload_offset=512,chunk_offset=400,descriptor_offset=440)]
    return [dict(name='second_block_original_index',args=[spans,3],kwargs={})]
