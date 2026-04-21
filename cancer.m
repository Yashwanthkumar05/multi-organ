clc; clear all; close all;

% =========================================================
%   CANCER DETECTION SYSTEM
%   Input  : Any medical scan image (Brain / Lung / Liver / Kidney)
%   Output : Image showing WHERE cancer is (highlight + border + label)
%
%   HOW TO USE:
%   1. Change LINE 14 to your image filename
%   2. Press F5
% =========================================================

% ▼▼▼ CHANGE THIS LINE ONLY ▼▼▼
image_path = 'brain.jpg';    % Your scan image filename
% ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

% ---------------------------------------------------------
% STEP 1 — LOAD IMAGE
% ---------------------------------------------------------
if ~isfile(image_path)
    error('Image not found: %s\nMake sure the image is in: %s', image_path, pwd);
end

raw = imread(image_path);
if size(raw,3) == 3
    img = rgb2gray(raw);
else
    img = raw;
end
img = imresize(img, [512 512]);
fprintf('Loaded: %s\n', image_path);

% ---------------------------------------------------------
% STEP 2 — AUTO DETECT ORGAN FROM IMAGE
% ---------------------------------------------------------
dark_frac   = sum(img(:) < 30)  / numel(img);   % black pixels = air
bright_frac = sum(img(:) > 200) / numel(img);   % very bright pixels
mean_int    = mean(img(:));

fname = lower(image_path);
if contains(fname,'brain') || contains(fname,'head') || contains(fname,'mri') || contains(fname,'bain')
    organ = 'brain';
elseif contains(fname,'lung') || contains(fname,'chest')
    organ = 'lung';
elseif contains(fname,'liver') || contains(fname,'abdom')
    organ = 'liver';
elseif contains(fname,'kidney') || contains(fname,'renal')
    organ = 'kidney';
elseif dark_frac > 0.45
    organ = 'lung';
elseif mean_int > 110 && bright_frac > 0.15
    organ = 'brain';
elseif mean_int > 60 && mean_int < 120
    organ = 'liver';
else
    organ = 'brain';
end
fprintf('Organ detected: %s\n', upper(organ));

% ---------------------------------------------------------
% STEP 3 — ENHANCE IMAGE (reduce noise, improve contrast)
% ---------------------------------------------------------
enhanced = histeq(img);                              % Histogram equalization
enhanced = imgaussfilt(double(enhanced), 1.0);       % Gaussian smoothing
enhanced = uint8(imadjust(uint8(enhanced)));         % Contrast stretch

% ---------------------------------------------------------
% STEP 4 — ISOLATE ORGAN REGION
% ---------------------------------------------------------
switch organ
    case 'brain'
        thresh     = max(graythresh(enhanced), 0.45);
        organ_mask = imbinarize(enhanced, thresh);
        organ_mask = imfill(imclose(organ_mask, strel('disk',12)), 'holes');
        organ_mask = keep_largest(organ_mask);

    case 'lung'
        organ_mask = ~imbinarize(enhanced, max(graythresh(enhanced)-0.1, 0.1));
        organ_mask = imfill(organ_mask, 'holes');
        organ_mask = bwareaopen(organ_mask, 3000);
        organ_mask = keep_top2(organ_mask);

    case 'liver'
        organ_mask = imbinarize(enhanced, max(graythresh(enhanced), 0.3));
        organ_mask = imfill(imclose(organ_mask, strel('disk',15)), 'holes');
        organ_mask = bwareaopen(organ_mask, 5000);
        organ_mask = keep_largest(organ_mask);

    case 'kidney'
        organ_mask = imbinarize(enhanced, max(graythresh(enhanced), 0.4));
        organ_mask = imfill(organ_mask, 'holes');
        organ_mask = bwareaopen(organ_mask, 2000);
        organ_mask = keep_top2(organ_mask);

    otherwise
        organ_mask = true(512, 512);
end

organ_pixels = uint8(double(enhanced) .* double(organ_mask));

% ---------------------------------------------------------
% STEP 5 — FIND CANCER REGION
%   Method: Statistical thresholding on organ pixels
%   Cancer = pixels significantly brighter (or darker for liver)
%   than the average healthy tissue
% ---------------------------------------------------------
pix = double(organ_pixels(organ_mask));
pix = pix(pix > 10);   % remove background zeros

mu = mean(pix);
sg = std(pix);

switch organ
    case 'brain'
        lo = mu + 0.8*sg;    % tumor = brighter than normal brain
        hi = mu + 3.5*sg;
    case 'lung'
        lo = mu + 0.8*sg;    % nodule = bright spot in dark lung
        hi = mu + 4.0*sg;
    case 'liver'
        lo = mu - 2.0*sg;    % lesion = darker than liver tissue
        hi = mu - 0.4*sg;
    case 'kidney'
        lo = mu + 0.6*sg;    % tumor = brighter region
        hi = mu + 3.5*sg;
end

lo = max(lo, 10);
hi = min(hi, 245);
if hi <= lo; hi = lo + 30; end

% Initial cancer candidate mask
cancer_raw = (double(organ_pixels) > lo) & ...
             (double(organ_pixels) < hi) & ...
             organ_mask;

% ---------------------------------------------------------
% STEP 6 — REFINE CANCER REGION
%   Region growing + morphological cleanup
% ---------------------------------------------------------
% Region growing — expand candidate regions
grown = cancer_raw;
for k = 1:8
    grown = imdilate(grown, strel('disk',3)) & cancer_raw;
end
if sum(grown(:)) < 50; grown = cancer_raw; end

% Active contour to fit boundary precisely
try
    if sum(grown(:)) > 10
        refined = activecontour(im2double(enhanced), grown, 60, 'Chan-Vese');
    else
        refined = grown;
    end
catch
    refined = grown;
end

% Morphological cleanup — remove tiny noise regions
cancer_mask = imclose(refined, strel('disk',4));
cancer_mask = imfill(cancer_mask, 'holes');
cancer_mask = bwareaopen(cancer_mask, 80);   % remove regions < 80 pixels

% ---------------------------------------------------------
% STEP 7 — CALCULATE RESULTS
% ---------------------------------------------------------
props      = regionprops(cancer_mask, 'Area','Centroid','BoundingBox','Perimeter');
num_cancer = length(props);
organ_area  = sum(organ_mask(:));
cancer_area = sum(cancer_mask(:));
pct         = (cancer_area / max(organ_area,1)) * 100;

% Severity assessment
if pct == 0
    diagnosis = 'NO CANCER DETECTED';
    risk      = 'NORMAL';
    risk_col  = [0.2 0.95 0.2];
elseif pct < 3
    diagnosis = 'SUSPICIOUS REGION';
    risk      = 'LOW RISK';
    risk_col  = [1.0 0.95 0.0];
elseif pct < 10
    diagnosis = 'CANCER LIKELY';
    risk      = 'HIGH RISK';
    risk_col  = [1.0 0.55 0.0];
else
    diagnosis = 'CANCER DETECTED';
    risk      = 'CRITICAL';
    risk_col  = [0.95 0.1 0.1];
end

fprintf('\n--- RESULT ---\n');
fprintf('Diagnosis  : %s\n', diagnosis);
fprintf('Risk       : %s\n', risk);
fprintf('Involvement: %.2f%%\n', pct);
fprintf('Regions    : %d\n', num_cancer);

% ---------------------------------------------------------
% STEP 8 — BUILD OUTPUT IMAGE
%   Red fill    = cancer region
%   Yellow border = cancer boundary
%   Green border  = organ boundary
%   White label  = region number + area
% ---------------------------------------------------------
out = repmat(img, [1 1 3]);   % start with grayscale as RGB
R = out(:,:,1);
G = out(:,:,2);
B = out(:,:,3);

% GREEN outline = organ boundary
organ_edge = edge(organ_mask, 'canny');
R(organ_edge) = 0;   G(organ_edge) = 220; B(organ_edge) = 0;

% RED fill = cancer region (semi-transparent look)
R(cancer_mask) = min(double(R(cancer_mask)) * 0.4 + 200, 255);
G(cancer_mask) = uint8(double(G(cancer_mask)) * 0.2);
B(cancer_mask) = uint8(double(B(cancer_mask)) * 0.2);

% YELLOW border = cancer boundary (thick — 4 pixels)
cancer_edge = edge(cancer_mask, 'canny');
cancer_edge  = imdilate(cancer_edge, strel('disk', 2));
R(cancer_edge) = 255; G(cancer_edge) = 230; B(cancer_edge) = 0;

out(:,:,1) = R; out(:,:,2) = G; out(:,:,3) = B;

% BOUNDING BOX — yellow rectangle around each cancer region
for k = 1:num_cancer
    bb = props(k).BoundingBox;
    x1 = max(round(bb(1)),   1);
    y1 = max(round(bb(2)),   1);
    x2 = min(round(bb(1)+bb(3)), 512);
    y2 = min(round(bb(2)+bb(4)), 512);
    thick = 3;
    for t = 0:thick
        if y1+t <= 512; out(y1+t, x1:x2, 1)=255; out(y1+t, x1:x2, 2)=255; out(y1+t, x1:x2, 3)=0; end
        if y2-t >= 1;   out(y2-t, x1:x2, 1)=255; out(y2-t, x1:x2, 2)=255; out(y2-t, x1:x2, 3)=0; end
        if x1+t <= 512; out(y1:y2, x1+t, 1)=255; out(y1:y2, x1+t, 2)=255; out(y1:y2, x1+t, 3)=0; end
        if x2-t >= 1;   out(y1:y2, x2-t, 1)=255; out(y1:y2, x2-t, 2)=255; out(y1:y2, x2-t, 3)=0; end
    end
end

% ---------------------------------------------------------
% STEP 9 — DISPLAY OUTPUT
% ---------------------------------------------------------
fig = figure('Name','Cancer Detection Output','NumberTitle','off', ...
             'Color',[0.05 0.05 0.08]);
try
    set(fig,'WindowState','maximized');
catch
    set(fig,'Units','normalized','OuterPosition',[0 0 1 1]);
end

% Left panel — original
subplot(1,3,1);
imshow(img,[]);
title({'ORIGINAL SCAN'; sprintf('Organ: %s', upper(organ))}, ...
      'Color','w','FontSize',12,'FontWeight','bold');
set(gca,'Color',[0.05 0.05 0.08]);

% Middle panel — cancer location output
subplot(1,3,2);
imshow(out);
hold on;
% Add text labels on each cancer region
for k = 1:num_cancer
    cx = props(k).Centroid(1);
    cy = props(k).Centroid(2);
    ar = props(k).Area;
    % Label box
    text(cx, cy-20, sprintf(' C%d ', k), ...
         'Color','k','BackgroundColor','yellow', ...
         'FontSize',11,'FontWeight','bold','HorizontalAlignment','center');
    text(cx, cy+18, sprintf('%d px', ar), ...
         'Color','yellow','FontSize',9,'HorizontalAlignment','center');
end
hold off;
title({'CANCER LOCATION'; '■ Red=Cancer  ■ Yellow=Border  ■ Green=Organ'}, ...
      'Color','w','FontSize',12,'FontWeight','bold');
set(gca,'Color',[0.05 0.05 0.08]);

% Right panel — diagnosis report box
ax = subplot(1,3,3);
axis off;
set(ax,'Color',[0.05 0.05 0.08]);

y = 0.95;
text(0.5,y,'DIAGNOSIS REPORT','Units','normalized', ...
     'Color','w','FontSize',14,'FontWeight','bold','HorizontalAlignment','center');

y=y-0.08;
text(0.5,y,diagnosis,'Units','normalized', ...
     'Color',risk_col,'FontSize',13,'FontWeight','bold','HorizontalAlignment','center');

y=y-0.07;
text(0.5,y,sprintf('[ %s ]',risk),'Units','normalized', ...
     'Color',risk_col,'FontSize',12,'FontWeight','bold','HorizontalAlignment','center');

y=y-0.06;
text(0.5,y,repmat('─',1,35),'Units','normalized', ...
     'Color',[0.3 0.3 0.4],'FontSize',7,'HorizontalAlignment','center');

info_rows = {
    'Organ',        upper(organ);
    'Image',        image_path;
    'Cancer Area',  sprintf('%d pixels', cancer_area);
    'Organ Area',   sprintf('%d pixels', organ_area);
    'Involvement',  sprintf('%.2f%%', pct);
    'Regions',      sprintf('%d found', num_cancer);
    'Threshold Lo', sprintf('%.0f', lo);
    'Threshold Hi', sprintf('%.0f', hi);
};

for r = 1:size(info_rows,1)
    y = y - 0.072;
    text(0.05, y, info_rows{r,1}, 'Units','normalized', ...
         'Color',[0.65 0.70 0.85],'FontSize',10);
    text(0.95, y, info_rows{r,2}, 'Units','normalized', ...
         'Color','w','FontSize',10,'FontWeight','bold','HorizontalAlignment','right');
end

y = y - 0.09;
text(0.5,y,repmat('─',1,35),'Units','normalized', ...
     'Color',[0.3 0.3 0.4],'FontSize',7,'HorizontalAlignment','center');

% Per-region details
y = y - 0.06;
text(0.5,y,'REGION DETAILS','Units','normalized', ...
     'Color','w','FontSize',10,'FontWeight','bold','HorizontalAlignment','center');

for k = 1:min(num_cancer, 4)
    y = y - 0.065;
    ar = props(k).Area;
    cx = round(props(k).Centroid(1));
    cy = round(props(k).Centroid(2));
    text(0.5, y, sprintf('C%d: %d px  @ (%d,%d)', k, ar, cx, cy), ...
         'Units','normalized','Color','yellow','FontSize',9,'HorizontalAlignment','center');
end

if num_cancer == 0
    y = y - 0.065;
    text(0.5,y,'No cancer region found','Units','normalized', ...
         'Color',[0.2 0.95 0.2],'FontSize',10,'HorizontalAlignment','center');
end

sgtitle(sprintf('CANCER DETECTION  |  %s  |  %s  |  %.2f%% Involvement', ...
        upper(organ), diagnosis, pct), ...
        'Color',[0.85 0.92 1.0],'FontSize',13,'FontWeight','bold');

% Save output
saveas(fig, 'cancer_output.png');
fprintf('\nSaved: cancer_output.png\n');
fprintf('Done!\n');

% =========================================================
%   HELPER FUNCTIONS
% =========================================================

function out = keep_largest(bw)
    cc = bwconncomp(bw);
    if cc.NumObjects == 0; out = bw; return; end
    [~,i] = max(cellfun(@numel, cc.PixelIdxList));
    out = false(size(bw));
    out(cc.PixelIdxList{i}) = true;
end

function out = keep_top2(bw)
    cc = bwconncomp(bw);
    if cc.NumObjects == 0; out = bw; return; end
    [~,idx] = sort(cellfun(@numel, cc.PixelIdxList), 'descend');
    out = false(size(bw));
    for j = 1:min(2, cc.NumObjects)
        out(cc.PixelIdxList{idx(j)}) = true;
    end
end
