# 训练日志获取

> 走[opencli](https://github.com/jackwener/opencli)创建新的adaptor: Write new adapters end-to-end with opencli browser + the opencli-adapter-author skill, which guides from first recon through field decoding, code, and opencli browser verify.

## 步骤
1. 本地安装OpenCLI：
```shell
npm install -g @jackwener/opencli
```
2. 本地安装浏览器桥接扩展程序：
    - Download the latest opencli-extension-v{version}.zip from the GitHub Releases page.
    - Unzip it, open chrome://extensions, and enable Developer mode.c. 
    - Click Load unpacked and select the unzipped folder.
3. 验证安装成功：
```shell
opencli doctor
```
4. for human 执行操作：
```shell
opencli list
opencli hackernews top --limit 5
opencli bilibili hot --limit 5
```

5. **for agent** 执行操作
- 安装 skill

 ```shell
 npx skills add jackwener/opencli

 # or install only what you need:
npx skills add jackwener/opencli --skill opencli-adapter-author
npx skills add jackwener/opencli --skill opencli-autofix
npx skills add jackwener/opencli --skill opencli-browser
npx skills add jackwener/opencli --skill opencli-usage
npx skills add jackwener/opencli --skill smart-search
 ```

- 如何使用
```markdonw
The agent handles all the opencli browser commands internally — you just describe what you want done in natural language.
```

## 数据结果存储信息

|数据说明|存储地址|
|:--|:--|
|skill v0|/Users/wigi/PycharmProjects/openclaw_merchant_assistant/skills/inventory_patrol/skill.md|
|skill v0.5|data/inventory_patrol/skill_v0.5.md|
|raw testset|`data/inventory_patrol/eval_set.synthetic.jsonl`|
|skill.v0 50 case result|`artifacts/skills/inventory_patrol/baseline_v0.json`|
|skill.v0.5 50 case result|`artifacts/skills/inventory_patrol/baseline_v0.5.json`|