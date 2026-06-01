%% Multi-Frequency Steady-State Visual Evoked Potential Dataset
% Jing Mu, Shuo Liu, Anthony N. Burkitt, David B. Grayden
% 
% Use this script to cut data into trials.
% 
% Single-frequency: session 1
% Dual-frequency: sessions 2-5
% Tri-frequency: sessions 6-9

%% Note! %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 1. Before running this code, make sure that you are in the folder that
% stores the downloaded data. Check the path or current folder in Matlab to
% make sure you are in the right folder. Alternatively, you can set the
% path in line 41 below.
% 
% 2. The trial-separated data will be stored in a new folder in your
% current path with name 'Data_trials' by default. You can change the path
% and folder name in line 24 below. The folder then contains subfolders
% with participant number as folder names, then in those folders you will
% be able to find all trial-separated data.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Run this!
% Settings
scriptDir=fileparts(mfilename('fullpath'));
dataFolder=fullfile(scriptDir,'mat_data');    % Folder containing the original downloaded .mat session files.
folderName=fullfile(scriptDir,'Data_trials');   % You can set for folder name and path here. This is for the processed data in trials.
Participants=1;  % Select participants by entering the indices as an array. E.g. 'Participants=[10 15];' selects participant 10 and participant 15. 'Participants=1:35;' selects participants 1 to 35 (all participants).
Sessions=1;   % Select sessions by entering the indices as an array simiilar to above.

% Check if Participants and Sessions are valid
checkParticipants(Participants);
checkSessions(Sessions);

mkdir(folderName)    % Create a folder for trial separated data

for participant=Participants
    participantStr="P"+num2str(participant,'%02d');

    % Load data
    for ses=Sessions
        sesStr=sprintf('data_ses%d',ses);
        ses_temp=genvarname(sesStr);
        dataPath=fullfile(dataFolder,participantStr+'_Ses'+num2str(ses)+'.mat');
        eval([ses_temp '=load(dataPath).' sesStr ';'])
    end

    % Find onset
    r_trig=8;   % Trigger data in row 8
    for ses=Sessions
        sesStr=sprintf('data_ses%d',ses);
        ses_temp=eval(sesStr);
        trigStr=sprintf('triggers%d',ses);
        trig_temp=genvarname(trigStr);
        eval([trig_temp '=findOnset1(ses_temp,r_trig,1);']);
    end
    % Get rid of unintended triggers
    if participant==1
        if exist('triggers2','var')
            triggers2=triggers2(1:45);
        end
    elseif participant==3
        if exist('triggers1','var')
            triggers1=triggers1([1:12 15:26]);
        end
        if exist('triggers2','var')
            triggers2=triggers2([2:16 18:32 35:49]);
        end
        if exist('triggers3','var')
            triggers3=triggers3([1:15 17:46]);
        end
        if exist('triggers6','var')
            triggers6=triggers6([3:22 25:44]);
        end
    elseif participant==14
        if exist('triggers4','var')
            triggers4=triggers4(4:48);
        end
    elseif participant==22
        if exist('triggers7','var')
            triggers7=triggers7([1:20 22:41]);
        end
    elseif participant==31
        if exist('triggers5','var')
            triggers5=triggers5(10:54);
        end
    end

    % check numbers of triggers
    try
        if size(triggers1,2)~=24 || size(triggers2,2)~=45 || size(triggers3,2)~=45 || size(triggers4,2)~=45 || size(triggers5,2)~=45 || size(triggers6,2)~=40 || size(triggers7,2)~=40 || size(triggers8,2)~=40 || size(triggers9,2)~=40
            warning("Check trigger size!!!")
        end
    catch
    end

    % get test sequence
    testSeq=genTestSequence_MFSSVEP(participant);

    % Cut data into trials
    Fs=512; %Hz
    dataLength=5;   %s
    NOTrials_1=6;   %number of trials in 1F
    NOTrials_2=15;  %number of trials in 2F
    NOTrials_3=20;  %number of trials in 3F

    % Create a folder for each participant
    mkdir([folderName '/P' num2str(participant,'%02d')])
    
    for ses=Sessions
       switch ses
           case 1
               % ses 1 (1F)
               for testIdx=1:4
                    for trial=1:NOTrials_1
                        trig=NOTrials_1*(testIdx-1)+trial;

                        % get trial number
                        trial_num=data_ses1(r_trig,triggers1(trig));
                        str=sprintf('P%s_T%s_R%s_%s',num2str(participant,'%02d'),num2str(1),num2str(testIdx),num2str(trial_num));
                        temp=genvarname(str);
                        eval([temp '=data_ses1(1:7,(triggers1(trig)):(triggers1(trig)+Fs*dataLength-1));'])

                        % save to folder
                        save(folderName+"/P"+num2str(participant,'%02d')+"/"+str+".mat",str)
                    end
               end
           case {2 3 4 5}
               % ses 2-5 (2F)
                for testIdx=1:3
                    for trial=1:NOTrials_2
                        trig=NOTrials_2*(testIdx-1)+trial;

                        dataStr=sprintf('data_ses%s',num2str(ses));
                        datatemp=eval(dataStr);
                        trigStr=sprintf('triggers%s',num2str(ses));
                        trigtemp=eval(trigStr);

                        % get trial number
                        trial_num=datatemp(r_trig,trigtemp(trig));
                        test_num=testSeq(4+3*(ses-2)+testIdx);
                        str=sprintf('P%s_T%s_R%s_%s',num2str(participant,'%02d'),num2str(test_num),num2str(ses-1),num2str(trial_num));
                        temp=genvarname(str);
                        eval([temp '=datatemp(1:7,(trigtemp(trig)):(trigtemp(trig)+Fs*dataLength-1));'])

                        % save to folder
                        save(folderName+"/P"+num2str(participant,'%02d')+"/"+str+".mat",str)
                    end
                end
           case {6 7 8 9}
               % ses 6-9 (3F)
                for testIdx=1:2
                    for trial=1:NOTrials_3
                        trig=NOTrials_3*(testIdx-1)+trial;

                        dataStr=sprintf('data_ses%s',num2str(ses));
                        datatemp=eval(dataStr);
                        trigStr=sprintf('triggers%s',num2str(ses));
                        trigtemp=eval(trigStr);

                        % get trial number
                        trial_num=datatemp(r_trig,trigtemp(trig));
                        test_num=testSeq(4+12+2*(ses-6)+testIdx);
                        str=sprintf('P%s_T%s_R%s_%s',num2str(participant,'%02d'),num2str(test_num),num2str(ses-5),num2str(trial_num));
                        temp=genvarname(str);
                        eval([temp '=datatemp(1:7,(trigtemp(trig)):(trigtemp(trig)+Fs*dataLength-1));'])

                        % save to folder
                        save(folderName+"/P"+num2str(participant,'%02d')+"/"+str+".mat",str)
                    end
                end
       end
    end

    clearvars -except folderName Participants Sessions
end


%% findOnset
function onset=findOnset1(data,trig_channel,threshold)
    Fs=512;
    counter=0;
    lastCall=0;
    
    for i=1:length(data)
        if i-lastCall<Fs
            continue    % skip 1 second of recording after each detection
        end
        if data(trig_channel,i)>=threshold
           counter=counter+1;
           onset(counter)=i;
           lastCall=i;
        end
    end
end

%% genTestSequence_MFSSVEP
function seq=genTestSequence_MFSSVEP(participant_index)
    seq_1f=[1 1 1 1];
    
    seq_2f1=[1 2 3, 2 3 1, 3 1 2, 1 2 3]+20;
    seq_2f2=[3 1 2, 2 3 1, 1 3 2, 2 1 3]+20;
    seq_2f3=[3 2 1, 1 3 2, 3 2 1, 2 1 3]+20;
    seq_2f4=[2 1 3, 1 3 2, 3 2 1, 2 1 3]+20;
    seq_2f5=[3 2 1, 1 3 2, 2 3 1, 1 2 3]+20;
    seq_2f6=[3 1 2, 2 3 1, 3 1 2, 1 2 3]+20;
    seq_2f7=[3 1 2, 1 2 3, 2 3 1, 3 1 2]+20;
    seq_2f8=[2 3 1, 1 2 3, 3 2 1, 1 3 2]+20;
    seq_2f9=[2 1 3, 3 2 1, 2 1 3, 1 3 2]+20;
    
    seq_3f1=[31 32, 32 31, 32 31, 31 32];
    seq_3f2=[32 31, 31 32, 31 32, 32 31];
    
    seq_2f={seq_2f1 seq_2f2 seq_2f3 seq_2f4 seq_2f5 seq_2f6 seq_2f7 seq_2f8 seq_2f9};
    seq_3f={seq_3f1 seq_3f2};
    
    idx_2f=mod(participant_index,9);
    idx_3f=mod(participant_index,2);
    if idx_2f==0
        idx_2f=9;
    end
    if idx_3f==0
        idx_3f=2;
    end
    
    seq=[seq_1f seq_2f{idx_2f} seq_3f{idx_3f}];
    
end

%% Check if Participants array is valid
function checkParticipants(participants)
    for p=participants
        if p~=floor(p) || p<1 || p>35   % if not an integer or not between 1 and 35
            error('Incorrect participant index entered!');
        end
    end
end

%% Check if Sessions array is valid
function checkSessions(sessions)
    for s=sessions
        if s~=floor(s) || s<1 || s>9   % if not an integer or not between 1 and 35
            error('Incorrect session number entered!');
        end
    end
end
