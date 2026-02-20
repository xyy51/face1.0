using System;
using System.IO;
using System.Windows.Forms;
using OpenCvSharp;
using OpenCvSharp.Extensions;

namespace FaceRecognitionAccessControl
{
    public partial class Form1 : Form
    {
        // 基础摄像头/识别对象
        private VideoCapture _capture;
        private Timer _timer;
        private CascadeClassifier _faceDetector;

        // 门禁系统新增对象
        private Mat _registeredFaceMat; // 保存录入的人脸特征图
        private bool _isCheckingAccess; // 是否正在门禁识别
        private const double MATCH_THRESHOLD = 80; // 匹配阈值（≥80则开门）
        private string _faceSavePath = "registered_face.xml"; // 人脸特征保存路径

        public Form1()
        {
            InitializeComponent();

            // 初始化人脸检测器（替换成你的模型文件路径）
            string faceModelPath = @"E:\AAAbai\Project\1\face1\packages\haarcascade_frontalface_default.xml";
            _faceDetector = new CascadeClassifier(faceModelPath);

            // 初始化定时器（30ms刷新一次）
            _timer = new Timer();
            _timer.Interval = 30;
            _timer.Tick += Timer_Tick;

            // 加载已录入的人脸（如果有）
            LoadRegisteredFace();
        }

        #region 基础摄像头功能（原有）
        private void btnStart_Click(object sender, EventArgs e)
        {
            if (_capture == null || !_capture.IsOpened())
            {
                try
                {
                    _capture = new VideoCapture(0);
                    if (!_capture.IsOpened())
                    {
                        MessageBox.Show("摄像头打开失败！");
                        return;
                    }
                    _timer.Start();
                    btnStart.Text = "停止摄像头";
                }
                catch (Exception ex)
                {
                    MessageBox.Show("启动出错：" + ex.Message);
                }
            }
            else
            {
                _timer.Stop();
                _capture.Release();
                pbCamera.Image = null;
                btnStart.Text = "启动摄像头";
                lblResult.Text = "门禁状态：未识别";
                _isCheckingAccess = false;
                btnCheck.Text = "开始门禁识别";
            }
        }
        #endregion

        #region 门禁核心功能（新增）
        // 1. 录入授权人脸按钮点击事件
        private void btnRegister_Click(object sender, EventArgs e)
        {
            if (string.IsNullOrWhiteSpace(txtUserName.Text))
            {
                MessageBox.Show("请先输入用户名！");
                return;
            }
            if (_capture == null || !_capture.IsOpened())
            {
                MessageBox.Show("请先启动摄像头！");
                return;
            }

            // 从摄像头读取一帧画面，提取人脸
            using (Mat frame = new Mat())
            {
                _capture.Read(frame);
                if (frame.Empty())
                {
                    MessageBox.Show("画面为空，无法录入！");
                    return;
                }

                // 检测人脸并裁剪出纯人脸区域
                Mat faceMat = ExtractFaceFromFrame(frame);
                if (faceMat.Empty())
                {
                    MessageBox.Show("未检测到人脸，请正对摄像头！");
                    return;
                }

                // 保存人脸特征并显示
                _registeredFaceMat = faceMat.Clone();
                pbRegisteredFace.Image = BitmapConverter.ToBitmap(faceMat);
                SaveRegisteredFace(); // 保存到本地文件
                MessageBox.Show($"用户【{txtUserName.Text}】人脸录入成功！");
            }
        }

        // 2. 开始/停止门禁识别按钮点击事件
        private void btnCheck_Click(object sender, EventArgs e)
        {
            if (_registeredFaceMat == null || _registeredFaceMat.Empty())
            {
                MessageBox.Show("请先录入授权人脸！");
                return;
            }
            if (_capture == null || !_capture.IsOpened())
            {
                MessageBox.Show("请先启动摄像头！");
                return;
            }

            _isCheckingAccess = !_isCheckingAccess;
            if (_isCheckingAccess)
            {
                btnCheck.Text = "停止门禁识别";
                lblResult.Text = "门禁状态：正在识别...";
            }
            else
            {
                btnCheck.Text = "开始门禁识别";
                lblResult.Text = "门禁状态：未识别";
            }
        }

        // 3. 从画面中提取人脸（核心工具方法）
        private Mat ExtractFaceFromFrame(Mat frame)
        {
            using (Mat grayFrame = new Mat())
            {
                Cv2.CvtColor(frame, grayFrame, ColorConversionCodes.BGR2GRAY);
                Cv2.EqualizeHist(grayFrame, grayFrame);

                // 检测人脸
                Rect[] faces = _faceDetector.DetectMultiScale(grayFrame, 1.1, 5, HaarDetectionTypes.ScaleImage, new Size(50, 50));
                if (faces.Length == 0) return new Mat();

                // 取第一个检测到的人脸（默认正对的人脸）
                Rect faceRect = faces[0];
                Mat faceMat = new Mat(frame, faceRect); // 裁剪出人脸区域
                // 统一人脸尺寸（方便匹配）
                Cv2.Resize(faceMat, faceMat, new Size(150, 150));
                return faceMat;
            }
        }

        // 4. 人脸匹配（计算相似度）
        private double MatchFaces(Mat face1, Mat face2)
        {
            // 转为灰度图
            using (Mat gray1 = new Mat(), gray2 = new Mat())
            {
                Cv2.CvtColor(face1, gray1, ColorConversionCodes.BGR2GRAY);
                Cv2.CvtColor(face2, gray2, ColorConversionCodes.BGR2GRAY);

                // 使用OpenCV的模板匹配计算相似度
                using (Mat result = new Mat())
                {
                    Cv2.MatchTemplate(gray1, gray2, result, TemplateMatchModes.CCoeffNormed);
                    // 获取最大匹配值（0~1，转为百分比）
                    Cv2.MinMaxLoc(result, out double minVal, out double maxVal);
                    return maxVal * 100;
                }
            }
        }

        // 5. 保存录入的人脸到本地
        private void SaveRegisteredFace()
        {
            if (_registeredFaceMat != null && !_registeredFaceMat.Empty())
            {
                using (FileStorage fs = new FileStorage(_faceSavePath, FileStorage.Mode.Write))
                {
                    fs.Write("registered_face", _registeredFaceMat);
                }
            }
        }

        // 6. 加载本地保存的人脸
        private void LoadRegisteredFace()
        {
            if (File.Exists(_faceSavePath))
            {
                using (FileStorage fs = new FileStorage(_faceSavePath, FileStorage.Mode.Read))
                {
                    _registeredFaceMat = fs["registered_face"].ReadMat();
                    pbRegisteredFace.Image = BitmapConverter.ToBitmap(_registeredFaceMat);
                }
            }
        }
        #endregion

        #region 定时器刷新画面（升级后）
        private void Timer_Tick(object sender, EventArgs e)
        {
            try
            {
                using (Mat frame = new Mat())
                {
                    _capture.Read(frame);
                    if (frame.Empty()) return;

                    // 检测所有人脸并画框
                    using (Mat grayFrame = new Mat())
                    {
                        Cv2.CvtColor(frame, grayFrame, ColorConversionCodes.BGR2GRAY);
                        Cv2.EqualizeHist(grayFrame, grayFrame);

                        Rect[] faces = _faceDetector.DetectMultiScale(grayFrame, 1.1, 5, HaarDetectionTypes.ScaleImage, new Size(50, 50));
                        foreach (Rect face in faces)
                        {
                            // 门禁识别中：根据匹配结果改框的颜色
                            if (_isCheckingAccess && _registeredFaceMat != null && !_registeredFaceMat.Empty())
                            {
                                // 提取当前帧的人脸
                                Mat currentFace = new Mat(frame, face);
                                Cv2.Resize(currentFace, currentFace, new Size(150, 150));
                                // 计算相似度
                                double matchScore = MatchFaces(currentFace, _registeredFaceMat);

                                // 匹配成功（绿色框+开门提示）
                                if (matchScore >= MATCH_THRESHOLD)
                                {
                                    Cv2.Rectangle(frame, face, Scalar.Green, 3);
                                    Cv2.PutText(frame, $"匹配度：{matchScore:F1}% 开门成功",
                                                new Point(face.X, face.Y - 10),
                                                HersheyFonts.HersheySimplex, 0.6, Scalar.Green, 2);
                                    lblResult.Text = $"门禁状态：匹配成功！用户名：{txtUserName.Text} 匹配度：{matchScore:F1}%";
                                }
                                // 匹配失败（红色框+未授权）
                                else
                                {
                                    Cv2.Rectangle(frame, face, Scalar.Red, 3);
                                    Cv2.PutText(frame, $"匹配度：{matchScore:F1}% 未授权",
                                                new Point(face.X, face.Y - 10),
                                                HersheyFonts.HersheySimplex, 0.6, Scalar.Red, 2);
                                    lblResult.Text = $"门禁状态：未授权！匹配度：{matchScore:F1}%";
                                }
                                currentFace.Dispose();
                            }
                            // 未识别：默认红色框
                            else
                            {
                                Cv2.Rectangle(frame, face, Scalar.Red, 2);
                            }
                        }
                    }

                    pbCamera.Image = BitmapConverter.ToBitmap(frame);
                }
            }
            catch (Exception ex)
            {
                MessageBox.Show("画面刷新出错：" + ex.Message);
                _timer.Stop();
                btnStart.Text = "启动摄像头";
                btnCheck.Text = "开始门禁识别";
                _isCheckingAccess = false;
            }
        }
        #endregion

        // 窗体关闭释放资源
        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            base.OnFormClosing(e);
            _timer?.Stop();
            _capture?.Release();
            _faceDetector?.Dispose();
            _registeredFaceMat?.Dispose();
        }

        // 绑定新增按钮的事件（双击按钮自动生成，这里是示例）
        private void btnRegister_Click_1(object sender, EventArgs e)
        {
            btnRegister_Click(sender, e);
        }

        private void btnCheck_Click_1(object sender, EventArgs e)
        {
            btnCheck_Click(sender, e);
        }

        private void InitializeComponent()
        {
            this.SuspendLayout();
            // 
            // Form1
            // 
            this.ClientSize = new System.Drawing.Size(614, 561);
            this.Name = "Form1";
            this.ResumeLayout(false);

        }
    }
}