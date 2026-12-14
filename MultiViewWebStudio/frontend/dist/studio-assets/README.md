# 浏览器资产

## 字体

界面使用 [Noto Sans SC](noto-sans-sc.woff2)，随附 [SIL Open Font License](OFL-Noto-Sans-SC.txt)。

## 3D 查看器材质

`materials/brown-photostudio-02.rgba16f` 来自论文展示 Blender 模板内嵌的摄影棚 HDRI。由 4096 × 2048 的线性 Rec.709 EXR 按 8 × 8 像素求平均，得到 512 × 256 的等距柱状环境贴图。按从北极到南极的行顺序保存为小端 RGBA float16，Alpha 固定为 1。浏览器以 reference 的 −Y 为上方采样环境光。原始素材采用 CC0。 [Brown Photostudio 02](https://polyhaven.com/a/brown_photostudio_02) · [Poly Haven 许可](https://polyhaven.com/license)

`materials/satin-grain.webp` 是 256 × 256 的无损周期性材质贴图。红、蓝通道保存 X、Z 方向的微表面斜率，按 `(值 − 0.5) × 0.20` 解码。绿通道保存约 0.36–0.48 的粗糙度。贴图按线性材质数据采样，每两个棋盘格重复一次。

## 视频预检

`mediainfo/` 包含 MediaInfo.js 0.3.9 的浏览器 ESM 和 WebAssembly 发行文件，来源为 [MediaInfo.js 的 npm 发行包](https://www.npmjs.com/package/mediainfo.js/v/0.3.9)。许可证见 [LICENSE.txt](mediainfo/LICENSE.txt)。Studio 通过 `/studio-assets/mediainfo/` 静态路径加载这两个文件。
