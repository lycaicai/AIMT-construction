function mat2json(inputFolder)
% Convert source MATLAB groundTruth labels to JSON.
% Example: mat2json('path/to/Video_V')
if nargin < 1 || isempty(inputFolder)
    inputFolder = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'source_data', 'Video_V');
end
outputFolder = fullfile(inputFolder, 'json');

% 创建输出文件夹
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

% 遍历文件夹中所有 .mat 文件
matFiles = dir(fullfile(inputFolder, '*.mat'));

for k = 1:length(matFiles)
    matName = matFiles(k).name;
    matPath = fullfile(inputFolder, matName);
    data = load(matPath);

    % 检查是否包含 groundTruth 对象
    if isfield(data, 'gTruth') && isa(data.gTruth, 'groundTruth')
        gTruth = data.gTruth;

        % 提取标注数据
        labelData = gTruth.LabelData;  % 通常是 table

        % 将 table 转换为结构数组
        labelStruct = table2struct(labelData);

        % 如果有多个标签类别，每一列可能是一个 cell 数组或 table，逐一转换
        for i = 1:length(labelStruct)
            fields = fieldnames(labelStruct(i));
            for j = 1:length(fields)
                val = labelStruct(i).(fields{j});
                % 转换 cell 数组为结构体数组（如果有）
                if iscell(val)
                    labelStruct(i).(fields{j}) = val;
                end
            end
        end

        % JSON 编码
        jsonText = jsonencode(labelStruct);
        jsonText = prettyjson(jsonText);

        % 保存文件
        [~, baseName, ~] = fileparts(matName);
        jsonFile = fullfile(outputFolder, [baseName '.json']);
        fid = fopen(jsonFile, 'w');
        fwrite(fid, jsonText, 'char');
        fclose(fid);

        fprintf('✔ 已转换：%s\n', matName);
    else
        fprintf('⚠ 跳过文件（不是 groundTruth）：%s\n', matName);
    end
end

end % mat2json

% JSON 美化函数
function out = prettyjson(jsonStr)
    if verLessThan('matlab', '9.1')
        out = jsonStr;
        return;
    end
    try
        parsed = jsondecode(jsonStr);
        out = jsonencode(parsed, 'PrettyPrint', true);
    catch
        out = jsonStr;
    end
end
