# Apogee — 3D 花海（Three.js）

单屏 3D 花园页面，无滚动、全视口 WebGL 渲染。原模板复刻自
`github.com/vikod3/flowergardenthreejs`，**已将全部依赖本地化，不依赖任何 CDN**。

---

## 用 VS Code 打开这个项目

1. VS Code 菜单 `文件` → `打开文件夹`，选 **`E:\ATB protrait2\3dprotrait`**
   （或在任意终端执行 `code "E:\ATB protrait2\3dprotrait"`）
2. 左侧资源管理器里右键 `index.html` → **`Open with Live Server`**
3. 浏览器打开 `http://127.0.0.1:5500/index.html`。改 `main.js` 保存后页面自动刷新

> 如果状态栏右下角没有 `Go Live` 按钮，说明 Live Server 扩展没装。
> 扩展面板搜 `Live Server`（作者 Ritwick Dey）装上即可。

## 四种打开方式

**方式一（VS Code 内置任务，不依赖任何扩展，最稳）**：按 `Ctrl+Shift+B`。
任务定义在 `.vscode/tasks.json`，会起服务在 **5510**，然后访问
`http://127.0.0.1:5510/index.html`。
（`Ctrl+Shift+P` → `Tasks: Run Task` 可以看到全部任务）

**方式二（Live Server 扩展）**：右键 `index.html` → `Open with Live Server`。
访问 `http://127.0.0.1:5500/index.html`，保存文件后浏览器自动刷新。

**方式三（一键）**：双击 `serve.cmd`，会自动起本地服务并打开浏览器。
访问 `http://127.0.0.1:5510/index.html`，关掉那个黑窗口即停止服务。

**方式四（命令行）**：在本目录执行 `py -3 -m http.server 5510`，
然后访问 `http://127.0.0.1:5510/index.html`。

> 端口特意错开：Live Server 用 **5500**，其余方式用 **5510**，
> 这样可以同时开着，不会互抢端口。

### Live Server 的右键菜单没出现？

先按 `Ctrl+Shift+P`，输入 `Live Server`：

- **能搜到 `Live Server: Open with Live Server`** → 扩展本身是好的，
  直接用这个命令启动即可，不必依赖右键菜单。
- **搜不到** → 扩展没被激活。**完全退出 VS Code 再重新打开这个项目**
  （注意是退出整个程序，不是关掉窗口）。

  原因：Live Server 只声明了 `onStartupFinished` 这一个激活事件，而这个事件
  在「VS Code 已在运行、之后新开的窗口」里不一定会生效。实测数据
  （同一台机器、同一个 VS Code 会话）：

  | 窗口 | 创建时刻 | Live Server |
  |---|---|---|
  | VS Code 启动时就存在的窗口 | 启动后 3 秒 | ✅ 激活 |
  | 之后新开的窗口 | 启动后 8 分钟 | ❌ 未激活 |
  | 之后新开的窗口 | 启动后 38 分钟 | ❌ 未激活 |

  这也是为什么**方式一更可靠**——它用 VS Code 内置的任务系统，不依赖任何扩展。

### ⚠️ 不能直接双击 index.html

会看到纯黑页面。原因不是文件坏了，是浏览器的安全限制：

`main.js` 是 ES 模块（`type="module"`），而**在 `file://` 协议下，
浏览器拒绝以模块方式加载本地文件**——页面的 origin 是 `null`，会被 CORS 拦掉，
控制台报 `has been blocked by CORS policy`。

这也意味着一个取舍：**"依赖完全本地"和"双击 html 就能开"不能同时成立**。
本地依赖必须走 HTTP，走 HTTP 就必须起服务。之前那版能双击，是因为依赖走了 CDN。

---

## 目录结构

```
3dprotrait/
├── .vscode/
│   └── tasks.json      Ctrl+Shift+B 一键起本地服务（不依赖任何扩展）
├── index.html          页面骨架 + UI 覆盖层（Tailwind 类名写在这里）
├── main.js             ★ 3D 场景的全部逻辑，改这个文件
├── serve.cmd           一键本地服务
├── README.md           本文件（怎么跑起来）
├── CUSTOMIZE.md        ★ 改东西看这个（文字 / 颜色 / 辉光 / 相机）
└── vendor/             本地依赖，一般不用动
    ├── tailwind.js         Tailwind 3.4.16（浏览器端 JIT 构建版）
    ├── fonts/
    │   ├── STIXTwoText-Regular.woff2   标题衬线体
    │   ├── STIXTwoText-Italic.woff2
    │   └── SuisseIntl.woff2            正文无衬线体
    └── three/             three.js 0.170.0
        ├── build/three.module.js        核心
        └── examples/jsm/                用到的 15 个附加模块
```

`vendor/` 下的文件是按 `main.js` 的实际 import 依赖图抽取的，只含用到的部分
（three.js 完整包有 1000+ 文件，这里只有 15 个）。**新增 import 时需要注意**：
如果引用了 `vendor/three/examples/jsm/` 里没有的模块，需要把对应文件补进来。

---

## 可改的地方

**★ 完整的修改指南见 [`CUSTOMIZE.md`](./CUSTOMIZE.md)** —— 文字、配色、花朵颜色、
辉光、相机、性能，每一项都标了「文件 + 行号 + 搜索关键词」，以及改坏后怎么回退。

下面只列最常动的几个。`main.js` 里最常调的常量都在文件顶部的 `constants` 区：

| 常量 | 含义 | 现值 |
|---|---|---|
| `GRASS_COUNT` | 草叶数量（实例化） | 15000 |
| `FLOWER_COUNT` | 花的数量 | 950 |
| `SIM` | 风场流体网格分辨率 | 128 |
| `FIELD` | 流体覆盖的世界尺寸 | 56 |
| `FIREFLY_COUNT` | 萤火虫数量 | 110 |
| `PARTICLES_W/H` | GPU 粒子（32×16 = 512） | 32 / 16 |
| `BURST_MAX` | 点击萤火虫的粒子池容量 | 900 |
| `BURST_PER_CLICK` | 每次点击浮现几只 | 16 |
| `BURST_SPREAD` | 落点散布半径（想更散就调大） | 4.8 |

其他常用调整点：

- **风的强弱**：`WIND_GLSL` 里的 `windAt()`，改 `gust` 系数或 `amb` 的倍率
- **摄像机**：`camera.position` / `controls.minDistance` / `maxPolarAngle`
- **花的配色**：`flowerInstanceAttrs` 里的 `warm` / `cool` 调色板数组
- **辉光强度**：`UnrealBloomPass` 的第二个参数（现值 `0.75`）
- **残影拖尾**：`AfterimagePass(0.45)`，数值越大拖尾越长
- **点击浮现的绿色萤火虫**：`main.js` 第 618-767 行的 `burst` 系统。它们从**点击处下方的
  花丛里**零散浮现（不是从鼠标那一点爆开），再盘旋升起、在空中淡出。数量/散布在第 22-34 行、
  颜色在第 706 行、上升与盘旋在第 660-666 行。完整说明见 [`CUSTOMIZE.md`](./CUSTOMIZE.md) 第五节

改完保存，Live Server 会自动刷新。

### 一个已知的观感特性

花的位置用 `Math.random()` 生成，**没有固定种子**，所以每次刷新构图都不同。
偶尔会有一朵大花刚好生成在镜头正前方，花瓣辉光铺满整屏、压掉标题对比度。
这是上游模板的固有行为。如果想固定下来，可以把 `Math.random()` 换成带种子的
伪随机函数（如 mulberry32）；如果想避免花挡住镜头，可以给靠近相机的位置设禁植半径。

---

## 授权提醒

`vendor/fonts/SuisseIntl.woff2` 是 **Swiss Typefaces 的商业字体**（Suisse Int'l）。
原模板也是从第三方字体站外链加载的。本地自用没问题，
但如果这个页面要公开发布，请确认字体授权，或换用免费替代（如 Inter / Geist）。

`three.js` 为 MIT 许可，`STIX Two Text` 为 SIL OFL 许可，均可自由使用。
