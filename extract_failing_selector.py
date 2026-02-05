import json
from pathlib import Path
from helper.helper_func import read_json_file, destructure_dict
from helper.embedder import embed_query
from helper.tranform_cosine import (convert_to_numpy_arr ,
                                    convert_query_to_numpy_arr,
                                    normalize_for_cosine_similarity_search)
from helper.embedder import Vector
from testing import (load_saved_faiss_index, 
                     map_to_json_list, 
                     search_for_similarity)
import pprint
from typing import Dict, List, Any
import numpy as np

BASE_DIR = Path(__file__).parent
NEW_DATA_PATH = BASE_DIR / 'data' / 'NEW2_selector_listbox.json'

OLD_DATA_PATH = BASE_DIR / 'data' / 'old_selector_listbox.json'

TARGET_PATH = BASE_DIR / "data" / "log_file.json"
FAISS_INDEX = BASE_DIR / 'faiss_index_ui.bin'

NEAREST_NEIGHBOR = 5

new_data = read_json_file(NEW_DATA_PATH)
new_data_source = destructure_dict(new_data)

old_data = read_json_file(OLD_DATA_PATH)
old_data_source = destructure_dict(old_data)


def map_old_node_uid_to_ui_obj(arg_list_of_old_node_uid: List[str]) -> List[str]:
    list_str_obj_to_embed: List[str] = []
    key_to_find = set(arg_list_of_old_node_uid)
    matched_node = set(old_data.keys())

    result = key_to_find & matched_node
    print(result)

    tmp_old_ui_tree: Dict[str, Any] = {}
    for node in result:
        print(f"Found nodes: {node}")
        tmp_old_ui_tree[node] = old_data.get(node)

    list_str_obj_to_embed = destructure_dict(tmp_old_ui_tree)
    return list_str_obj_to_embed

def failed_map_to_old(ls_of_failed_selector: List[str]):
    ls_of_embedded_fail_to_old: List[str] = []
    for failed_selector in ls_of_failed_selector:
        print(f"Failed key: {failed_selector}")
        embedded_failed_selector = embed_query(failed_selector)
        conv = convert_query_to_numpy_arr(embedded_failed_selector)
        norm = normalize_for_cosine_similarity_search(conv)
        ls_of_embedded_fail_to_old.append(norm)


def extract_failing_test(arg_target_path: Path):
    list_failed_test: List[Dict, str] = []
    response = read_json_file(arg_target_path)
    for item in response:
        if item.get("outcome") != "failed":
            continue
        list_failed_test.append(item)
    return list_failed_test

def extract_fail_test_selector_key(ls_of_failed_test: List[Dict, str]) -> str:
    list_of_failed_selector_key: List[str] = []
    for item in ls_of_failed_test:
        failed_selector_key = item.get("failed_key")
        print(f"Failed selector key: {failed_selector_key}")
        list_of_failed_selector_key.append(failed_selector_key)
    return list_of_failed_selector_key

# this function embeds and normalizes all failed selectors
def data_transformation(arg_list_failed_selector_key_and_struct: List[str]):
    list_of_embedded_selector: List[np.ndarray] = []
    for selector in arg_list_failed_selector_key_and_struct:
        print(f"embedding {selector}...")
        embedded_selector = embed_query(selector)
        print(f"embedded result: {embedded_selector}")
        selector_nparr = convert_to_numpy_arr(embedded_selector)
        print(f"ndarray: {selector_nparr}")
        normalized_query = normalize_for_cosine_similarity_search(selector_nparr)
        list_of_embedded_selector.append(normalized_query)
    return list_of_embedded_selector
    
def compare_old_to_new(arg_list_of_embedded_selector:List[np.ndarray]):
    stringified_index_path = str(FAISS_INDEX)
    index = load_saved_faiss_index(stringified_index_path)
    for selector in arg_list_of_embedded_selector:
        score, matches = search_for_similarity(selector, NEAREST_NEIGHBOR, index)
        print(f"\nClosest neighbor's cosine similarity: (read left to right): {score[0]}")
        print(f"Matching elements: ")
        map_to_json_list(matches[0], new_data_source)
    
failed_test = extract_failing_test(TARGET_PATH)
list_failed_selector_key = extract_fail_test_selector_key(failed_test)
old_selector_and_struct = map_old_node_uid_to_ui_obj(list_failed_selector_key)
pprint.pprint(old_selector_and_struct)

list_of_embedded = data_transformation(old_selector_and_struct)
compare_old_to_new(list_of_embedded)