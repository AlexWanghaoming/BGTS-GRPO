from bs4 import BeautifulSoup
from bs4.element import Comment
from urllib.parse import quote
import requests
import copy
import json
import os
from typing import Optional

from ..core_algos import BaseEnv, Node
from .prompt import webshop_error_ob


WEBSHOP_URL = os.environ.get("WEBSHOP_URL", "http://127.0.0.1:3000").rstrip("/")
ACTION_TO_TEMPLATE = {
    'Description': 'description_page.html',
    'Features': 'features_page.html',
    'Reviews': 'review_page.html',
    'Attributes': 'attributes_page.html',
}


def clean_str(p):
    return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")


def tag_visible(element):
    ignore = {'style', 'script', 'head', 'title', 'meta', '[document]'}
    return (
            element.parent.name not in ignore and not isinstance(element, Comment)
    )


def webshop_text(session, page_type, query_string='', page_num=1, asin='', options={}, subpage='', **kwargs):

    # Flask decodes %2F before matching its single-segment keywords route.
    # Keep slash-separated search terms as words instead of URL path segments.
    query_string = quote(json.dumps([query_string.replace('/', ' ')]), safe='')
    options = quote(str(options), safe='')
    max_prod_cnt = 3


    if page_type == 'init':
        url = (
            f'{WEBSHOP_URL}/{session}'
        )
    if page_type == 'search':
        url = (
            f'{WEBSHOP_URL}/search_results/{session}/'
            f'{query_string}/{page_num}'
        )
    elif page_type == 'item':
        url = (
            f'{WEBSHOP_URL}/item_page/{session}/'
            f'{asin}/{query_string}/{page_num}/{options}'
        )
    elif page_type == 'item_sub':
        url = (
            f'{WEBSHOP_URL}/item_sub_page/{session}/'
            f'{asin}/{query_string}/{page_num}/{subpage}/{options}'
        )
    elif page_type == 'end':
        url = (
            f'{WEBSHOP_URL}/done/{session}/'
            f'{asin}/{options}'
        )
    # print(url)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    html = response.text
    html_obj = BeautifulSoup(html, 'html.parser')
    texts = html_obj.findAll(text=True)
    visible_texts = list(filter(tag_visible, texts))
    # visible_texts = [str(text).strip().strip('\\n') for text in visible_texts]
    # if page_type == 'end': import pdb; pdb.set_trace()
    if False:
        # For `simple` mode, return just [SEP] separators
        return ' [SEP] '.join(t.strip() for t in visible_texts if t != '\n')
    else:
        # Otherwise, return an observation with tags mapped to specific, unique separators
        observation = ''
        option_type = ''
        options = {}
        asins = []
        cnt = 0
        prod_cnt = 0
        just_prod = 0
        for t in visible_texts:
            if t == '\n': continue
            if t.replace('\n', '').replace('\\n', '').replace(' ', '') == '': continue
            # if t.startswith('Instruction:') and page_type != 'init': continue
            # print(t.parent.name, t)
            if t.parent.name == 'button':  # button
                processed_t = f'\n[{t}] '
            elif t.parent.name == 'label':  # options
                if f"'{t}'" in url:  # type: ignore
                    processed_t = f'[[{t}]]'
                    # observation = f'You have clicked {t}.\n' + observation
                else:
                    processed_t = f'[{t}]'
                options[str(t)] = option_type
                # options[option_type] = options.get(option_type, []) + [str(t)]
            elif t.parent.get('class') == ["product-link"]:  # product asins
                processed_t = f'\n[{t}] '
                if prod_cnt >= max_prod_cnt:
                    processed_t = ''
                prod_cnt += 1
                asins.append(str(t))
                just_prod = 0
            else:  # regular, unclickable text
                processed_t = '\n' + str(t) + ' '
                if cnt < 2 and page_type != 'init':
                    processed_t = ''
                if just_prod <= 2 and prod_cnt > max_prod_cnt:
                    processed_t = ''
                option_type = str(t)
                cnt += 1
            just_prod += 1
            observation += processed_t
        info = {}
        if options:
            info['option_types'] = options
        if asins:
            info['asins'] = asins
        if 'Your score (min 0.0, max 1.0)' in visible_texts:
            idx = visible_texts.index('Your score (min 0.0, max 1.0)')
            info['reward'] = float(visible_texts[idx + 1])
            observation = 'Your score (min 0.0, max 1.0): ' + (visible_texts[idx + 1])
        return clean_str(observation), info


# single mode, batch size = 1

# class WebShopEnv:
#     def __init__(self, sessions=None):
#         if sessions is None:
#             sessions = {}
#         self.sessions = sessions

#     def unsafe_step(self, session, action):
#         done = False
#         observation_ = None
#         if action == 'reset':
#             self.sessions[session] = {'session': session, 'page_type': 'init'}
#         elif action.startswith('think['):
#             observation = 'OK.'
#         elif action.startswith('search['):

#             # 注释该行，不再强制要求模型返回搜索界面，允许在各种情况下直接进行搜索
#             # assert self.sessions[session]['page_type'] == 'init'
#             query = action[7:-1]
#             self.sessions[session] = {'session': session, 'page_type': 'search',
#                                       'query_string': query, 'page_num': 1}
#         elif action.startswith('click['):
#             button = action[6:-1]
#             if button == 'Buy Now':
#                 assert self.sessions[session]['page_type'] == 'item'
#                 self.sessions[session]['page_type'] = 'end'
#                 done = True
#             elif button == 'Back to Search':
#                 assert self.sessions[session]['page_type'] in ['search', 'item_sub', 'item']
#                 self.sessions[session] = {'session': session, 'page_type': 'init'}
#             elif button == 'Next >':
#                 # 注释该行，允许模型浏览后续页面的内容
#                 # assert False # ad hoc page limitation
#                 assert self.sessions[session]['page_type'] == 'search'
#                 self.sessions[session]['page_num'] += 1
#             elif button == '< Prev':
#                 assert self.sessions[session]['page_type'] in ['search', 'item_sub', 'item']
#                 if self.sessions[session]['page_type'] == 'search':
#                     # assert False
#                     self.sessions[session]['page_num'] -= 1
#                 elif self.sessions[session]['page_type'] == 'item_sub':
#                     self.sessions[session]['page_type'] = 'item'
#                 elif self.sessions[session]['page_type'] == 'item':
#                     self.sessions[session]['page_type'] = 'search'
#                     self.sessions[session]['options'] = {}
#             elif button in ACTION_TO_TEMPLATE:
#                 assert self.sessions[session]['page_type'] == 'item'
#                 self.sessions[session]['page_type'] = 'item_sub'
#                 self.sessions[session]['subpage'] = button
#             else:
#                 if self.sessions[session]['page_type'] == 'search':
#                     assert button in self.sessions[session].get('asins', [])  # must be asins
#                     self.sessions[session]['page_type'] = 'item'
#                     self.sessions[session]['asin'] = button
#                 elif self.sessions[session]['page_type'] == 'item':
#                     assert 'option_types' in self.sessions[session]
#                     assert button in self.sessions[session]['option_types'], (
#                         button, self.sessions[session]['option_types'])  # must be options
#                     option_type = self.sessions[session]['option_types'][button]
#                     if not 'options' in self.sessions[session]:
#                         self.sessions[session]['options'] = {}
#                     self.sessions[session]['options'][option_type] = button
#                     observation_ = f'You have clicked {button}.'
#         else:
#             assert False
#         observation, info = webshop_text(**self.sessions[session])
#         if observation_:
#             observation = observation_
#         self.sessions[session].update(info)
#         reward = info.get('reward', 0.0)
#         return observation, reward, done

#     def step(self, action, session):
#         try:
#             # auto reset
#             if session not in self.sessions:
#                 self.sessions[session] = {'session': session, 'page_type': 'init'}

#             observation, score, done = self.unsafe_step(session, action)
#         except AssertionError as e:
#             # print(e)
#             observation = 'Invalid action!'
#             score = 0
#             done = False

#         # print(f"{action}\n{observation}")

#         return observation, score, done

#     def get_state(self):
#         return copy.deepcopy(self.sessions)

#     def close(self):
#         pass


class WebShopEnv(BaseEnv):
    def __init__(self, env_path: str, batch_size: int = 1):
        super().__init__(env_path, batch_size)

        self.env_path = env_path
        self.batch_size = batch_size

        self.sessions: list[dict] = [{} for _ in range(batch_size)]

    def unsafe_step(self, action: str, index: int) -> tuple[str, float, bool]:
        done = False
        observation_ = None
        if action == 'reset':
            self.sessions[index] = {'session': self.env_path, 'page_type': 'init'}
        elif action.startswith('think['):
            observation = 'OK.'
        elif action.startswith('search['):

            # 注释该行，不再强制要求模型返回搜索界面，允许在各种情况下直接进行搜索
            # assert self.sessions[session]['page_type'] == 'init'
            query = action[7:-1].replace('/', ' ').strip()
            assert query, "Search query must not be empty"
            self.sessions[index] = {'session': self.env_path, 'page_type': 'search',
                                      'query_string': query, 'page_num': 1}
        elif action.startswith('click['):
            button = action[6:-1]
            if button == 'Buy Now':
                assert self.sessions[index]['page_type'] == 'item'
                self.sessions[index]['page_type'] = 'end'
                done = True
            elif button == 'Back to Search':
                assert self.sessions[index]['page_type'] in ['search', 'item_sub', 'item']
                self.sessions[index] = {'session': self.env_path, 'page_type': 'init'}
            elif button == 'Next >':
                # 注释该行，允许模型浏览后续页面的内容
                # assert False # ad hoc page limitation
                assert self.sessions[index]['page_type'] == 'search'
                self.sessions[index]['page_num'] += 1
            elif button == '< Prev':
                assert self.sessions[index]['page_type'] in ['search', 'item_sub', 'item']
                if self.sessions[index]['page_type'] == 'search':
                    # assert False
                    self.sessions[index]['page_num'] -= 1
                elif self.sessions[index]['page_type'] == 'item_sub':
                    self.sessions[index]['page_type'] = 'item'
                elif self.sessions[index]['page_type'] == 'item':
                    self.sessions[index]['page_type'] = 'search'
                    self.sessions[index]['options'] = {}
            elif button in ACTION_TO_TEMPLATE:
                assert self.sessions[index]['page_type'] == 'item'
                self.sessions[index]['page_type'] = 'item_sub'
                self.sessions[index]['subpage'] = button
            else:
                if self.sessions[index]['page_type'] == 'search':
                    assert button in self.sessions[index].get('asins', [])  # must be asins
                    self.sessions[index]['page_type'] = 'item'
                    self.sessions[index]['asin'] = button
                elif self.sessions[index]['page_type'] == 'item':
                    assert 'option_types' in self.sessions[index]
                    assert button in self.sessions[index]['option_types'], (
                        button, self.sessions[index]['option_types'])  # must be options
                    option_type = self.sessions[index]['option_types'][button]
                    if not 'options' in self.sessions[index]:
                        self.sessions[index]['options'] = {}
                    self.sessions[index]['options'][option_type] = button
                    observation_ = f'You have clicked {button}.'
        else:
            assert False
        observation, info = webshop_text(**self.sessions[index])
        if observation_:
            observation = observation_
        self.sessions[index].update(info)
        reward = info.get('reward', 0.0)
        return observation, reward, done

    def step(self, actions: list[str]) -> tuple[list[str], list[float], list[bool]]:
        observations, scores, dones = [], [], []
        for index, action in enumerate(actions):
            try:
                # auto reset
                if not self.sessions[index]:
                    self.sessions[index] = {'session': self.env_path, 'page_type': 'init'}

                observation, score, done = self.unsafe_step(action, index)

            except AssertionError as e:
                observation = webshop_error_ob
                score = 0
                done = False

            observations.append(observation)
            scores.append(score)
            dones.append(done)

        return observations, scores, dones

    def reset(self) -> tuple[list[str], dict]:

        observations, scores, dones = self.step(["reset"] * self.batch_size)
        observations = [observation[len("\nWebShop \nInstruction:  \n"):] for observation in observations]

        return observations, dict(scores=scores, dones=dones)

    def get_state(self, index) -> dict:
        assert index < self.batch_size

        return copy.deepcopy(self.sessions[index])

    def set_states(self, states: list[dict]):

        self.sessions = states

    def close(self):
        pass


class WebshopNode(Node):
    def __init__(self, parent: Optional[Node], max_expand: int, env_id: Optional[str]=None):
        super().__init__(parent, max_expand, env_id)

        if self.parent is not None:
            self.ob = self.parent.ob
            self.name = self.parent.name
        else:
            # self.env_id is not None

            env = WebShopEnv(self.env_id)
            observations, info = env.reset()

            observation = observations[0]
            name = observation

            self.ob = observation
            self.name = name

    def create_env(self, batch_size: int = 1) -> WebShopEnv:

        env = WebShopEnv(env_path=self.env_id, batch_size=batch_size)

        return env


def load_jsonl(path):
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))

    return data


def load_webshop_env_path(data_split, env_num: Optional[int]=None, save_path: str='', restart=False):
    if env_num is None or env_num < 0:
        env_num = int('inf')

    if data_split == "train":
        env_num = min(env_num, 3000)
        start = 1500
    elif data_split == "test":
        env_num = min(env_num, 500)
        start = 0
    else:
        raise ValueError("run mode must be one of train, test")

    if restart and os.path.isfile(save_path):
        data = load_jsonl(save_path)

        fix_set = set()
        for index, item in enumerate(data):
            fix_set.add(item["path"])

        env_paths = []

        for idx in range(start, start + env_num):
            if f'fixed_{idx}' not in fix_set:
                env_paths.append(f'fixed_{idx}')
    else:
        env_paths = [f'fixed_{idx}' for idx in range(start, start + env_num)]

    return env_paths


if __name__ == "__main__":

    env_id = "fixed_1500"
    env = WebShopEnv(env_path=env_id)
    obs = env.reset()
    print(obs)

    while True:
        action = input("Action:")
        res = env.step([action])
        print(f"Result:\n{res}")

